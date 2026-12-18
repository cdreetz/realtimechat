import Darwin
import Foundation

/// A short-lived local rendezvous. The caller must match the accepted PID
/// to the signed instance returned by Launch Services before sending data.
final class BridgePeer {
    let path: String
    let fd: Int32
    private let directory: String
    private let dirFD: Int32
    private var bound: stat?
    private let lock = NSLock()
    private var closed = false

    private init(_ directory: String, _ dirFD: Int32, _ fd: Int32) {
        self.directory = directory
        self.dirFD = dirFD
        self.fd = fd
        path = directory + "/s"
    }

    private static func address(_ path: String, _ body: (UnsafePointer<sockaddr>, socklen_t) -> Int32) -> Bool {
        var addr = sockaddr_un()
        guard path.utf8.count < MemoryLayout.size(ofValue: addr.sun_path) else { return false }
        let size = MemoryLayout<sockaddr_un>.size
        addr.sun_len = UInt8(size)
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &addr.sun_path) { $0.copyBytes(from: path.utf8) }
        return withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { body($0, socklen_t(size)) == 0 }
        }
    }

    private static func configure(_ fd: Int32, listener: Bool = false) -> Bool {
        var yes: Int32 = 1
        var limit = timeval(tv_sec: 3, tv_usec: 0)
        let size = socklen_t(MemoryLayout<timeval>.size)
        return fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 &&
            fcntl(fd, F_SETFL, listener ? O_NONBLOCK : 0) == 0 &&
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size)) == 0 &&
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, size) == 0 &&
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, size) == 0
    }

    private static func peer(_ fd: Int32) -> pid_t? {
        var uid: uid_t = 0, gid: gid_t = 0
        var pid: pid_t = 0
        var size = socklen_t(MemoryLayout<pid_t>.size)
        guard getpeereid(fd, &uid, &gid) == 0, uid == geteuid(),
              getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &size) == 0,
              size == socklen_t(MemoryLayout<pid_t>.size), pid > 1, pid != getpid() else { return nil }
        return pid
    }

    private static func privateDirectory(_ value: stat) -> Bool {
        value.st_uid == geteuid() && value.st_mode & mode_t(S_IFMT) == mode_t(S_IFDIR) &&
            value.st_mode & 0o7777 == 0o700
    }

    private static func socketEntry(_ value: stat) -> Bool {
        value.st_uid == geteuid() && value.st_mode & mode_t(S_IFMT) == mode_t(S_IFSOCK) && value.st_nlink == 1
    }

    static func listen() -> BridgePeer? {
        var template = Array("/private/tmp/rt-b.XXXXXXXX".utf8CString)
        guard mkdtemp(&template) != nil else { return nil }
        let directory = String(cString: template)
        let dirFD = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard dirFD >= 0 else { return nil }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        let result = BridgePeer(directory, dirFD, fd)
        var root = stat(), entry = stat()
        guard fstat(dirFD, &root) == 0, privateDirectory(root),
              fd >= 0, configure(fd, listener: true),
              address(result.path, { Darwin.bind(fd, $0, $1) }),
              fstatat(dirFD, "s", &entry, AT_SYMLINK_NOFOLLOW) == 0, socketEntry(entry) else { return nil }
        result.bound = entry
        guard fchmodat(dirFD, "s", 0o600, AT_SYMLINK_NOFOLLOW) == 0,
              Darwin.listen(fd, 1) == 0,
              atexit_b({ [weak result] in result?.closeListener() }) == 0 else { return nil }
        return result
    }

    func take() -> (FileHandle, pid_t)? {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return nil }
        let client = accept(fd, nil, nil)
        guard client >= 0 else { return nil }
        guard Self.configure(client), let pid = Self.peer(client) else {
            Darwin.close(client)
            return nil
        }
        return (FileHandle(fileDescriptor: client, closeOnDealloc: true), pid)
    }

    static func connect(path: String, pid: pid_t) -> FileHandle? {
        var root = stat(), entry = stat()
        guard path.range(of: #"\A/private/tmp/rt-b\.[A-Za-z0-9]{8}/s\z"#, options: .regularExpression) != nil,
              lstat(String(path.dropLast(2)), &root) == 0, privateDirectory(root),
              lstat(path, &entry) == 0, socketEntry(entry), entry.st_mode & 0o7777 == 0o600 else { return nil }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        guard configure(fd), address(path, { Darwin.connect(fd, $0, $1) }), peer(fd) == pid else {
            Darwin.close(fd)
            return nil
        }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }

    // For a DispatchSourceRead, call this from the source's cancellation handler.
    func closeListener() {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return }
        closed = true
        if fd >= 0 { Darwin.close(fd) }
        defer { Darwin.close(dirFD) }
        var root = stat(), current = stat()
        guard fstat(dirFD, &root) == 0, Self.privateDirectory(root),
              lstat(directory, &current) == 0, root.st_dev == current.st_dev,
              root.st_ino == current.st_ino else { return }
        if let bound {
            guard fstatat(dirFD, "s", &current, AT_SYMLINK_NOFOLLOW) == 0, Self.socketEntry(current),
                  current.st_dev == bound.st_dev, current.st_ino == bound.st_ino else { return }
            unlinkat(dirFD, "s", 0)
        }
        rmdir(directory)
    }

    deinit { closeListener() }
}
