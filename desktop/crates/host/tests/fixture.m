// Disposable AppKit target. The test controls the document URL and can
// switch it during an AXEnabled read. Editing, ownership and AXPress use AppKit.
#import <AppKit/AppKit.h>
#import <dispatch/dispatch.h>
#import <libproc.h>
#import <math.h>
#import <stdio.h>
#import <stdlib.h>
#import <unistd.h>

@interface DocumentWindow : NSWindow
@property(copy) NSString *documentID;
@property BOOL armAfterDocumentRead;
@property BOOL switchOnButtonCheck;
@end

@implementation DocumentWindow
- (NSString *)accessibilityDocument {
    if (self.armAfterDocumentRead) {
        self.armAfterDocumentRead = NO;
        self.switchOnButtonCheck = YES;
    }
    return self.documentID;
}
@end

// Model a toolbar button retained across documents. Change the document
// only after AX has read the old one, during the subsequent button check.
@interface ToolbarButton : NSButton
@property BOOL syntheticBlue;
@end

@implementation ToolbarButton
- (void)drawRect:(NSRect)dirtyRect {
    if (!self.syntheticBlue) {
        [super drawRect:dirtyRect];
        return;
    }
    // The covered window is inactive. Keep the same readable label and
    // color in both activation states, using the actual native button.
    CGFloat unit = NSHeight(self.bounds) / 76;
    [[NSColor colorWithSRGBRed:0.01 green:0.32 blue:0.84 alpha:1] setFill];
    [[NSBezierPath bezierPathWithRoundedRect:self.bounds xRadius:12 * unit yRadius:12 * unit] fill];
    NSDictionary *style = @{
        NSFontAttributeName: [NSFont boldSystemFontOfSize:26 * unit],
        NSForegroundColorAttributeName: NSColor.whiteColor
    };
    NSSize size = [self.title sizeWithAttributes:style];
    [self.title drawAtPoint:NSMakePoint(NSMidX(self.bounds) - size.width / 2,
                                      NSMidY(self.bounds) - size.height / 2) withAttributes:style];
}

- (BOOL)isAccessibilityEnabled {
    DocumentWindow *window = (DocumentWindow *)self.window;
    if (window.switchOnButtonCheck) {
        window.switchOnButtonCheck = NO;
        window.documentID = @"file:///rt-ax-test/B";
    }
    return [super isAccessibilityEnabled];
}
@end

// No editable views, live materials or user-supplied strings in this card.
@interface ModelCard : NSView
@end
@implementation ModelCard
- (BOOL)isOpaque { return YES; }
- (void)drawRect:(NSRect)dirtyRect {
    [NSColor.whiteColor setFill];
    NSRectFill(self.bounds);
}
@end

// Model a virtualized list without moving real windows or opening a menu.
// The 65th row stays attached and enabled after it leaves the AX viewport.
@interface ListButton : NSButton
@property BOOL popup;
@end

@implementation ListButton
- (NSAccessibilityRole)accessibilityRole {
    return self.popup ? NSAccessibilityPopUpButtonRole : NSAccessibilityMenuButtonRole;
}
- (NSString *)accessibilityLabel { return self.title; }
- (id)accessibilityValue { return @"private selection"; }
- (BOOL)accessibilityPerformPress {
    return [self sendAction:self.action to:self.target];
}
@end

@interface Viewport : NSView
@property BOOL scrolledAway;
@property(strong) ListButton *button;
@end

@implementation Viewport
- (BOOL)isAccessibilityElement { return YES; }
- (NSAccessibilityRole)accessibilityRole { return NSAccessibilityListRole; }
- (NSArray *)accessibilityChildren { return self.subviews; }
- (NSArray *)accessibilityVisibleChildren {
    return self.scrolledAway ? @[] : @[self.subviews.lastObject];
}
@end

// Act like a user selecting the emoji between AXSelectedTextRange and
// AXSelectedTextRanges. Keep the same focused text area and document.
@interface SelectionEditor : NSTextView
@property NSUInteger readsUntilSelection;
@end

@implementation SelectionEditor
- (NSRange)accessibilitySelectedTextRange {
    return self.selectedRange;
}
- (NSArray<NSValue *> *)accessibilitySelectedTextRanges {
    if (self.readsUntilSelection > 0) {
        self.readsUntilSelection -= 1;
        if (self.readsUntilSelection == 0) self.selectedRange = NSMakeRange(1, 2);
    }
    return self.selectedRanges;
}
@end

// A foreground application need not have an AppKit launchDate. Use the
// kernel process start time, including microseconds, to reject PID reuse.
static uint64_t processStart(pid_t pid) {
    struct proc_bsdinfo info = {0};
    if (pid <= 1 || proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) != sizeof(info) ||
        info.pbi_pid != (uint32_t)pid || !info.pbi_start_tvsec) return 0;
    return info.pbi_start_tvsec * 1000000ULL + info.pbi_start_tvusec;
}

@interface Fixture : NSObject <NSApplicationDelegate>
@property(strong) DocumentWindow *window;
@property(strong) DocumentWindow *peer;
@property(strong) NSRunningApplication *previous;
@property uint64_t previousLaunch;
@property(strong) SelectionEditor *first;
@property(strong) SelectionEditor *other;
@property(strong) ToolbarButton *toolbar;
@property(strong) Viewport *list;
@property(strong) NSButton *lateKey;
@property NSUInteger presses;
@property NSUInteger menuPresses;
@property NSUInteger latePresses;
@property NSTimeInterval modelApproval;
@property NSTimeInterval modelCallback;
@end

@implementation Fixture
- (BOOL)previousStillRunning {
    if (!self.previous || !self.previousLaunch || self.previous.isTerminated ||
        self.previous.isHidden || self.previous.processIdentifier <= 1) return NO;
    return processStart(self.previous.processIdentifier) == self.previousLaunch;
}

- (BOOL)holdsFocus {
    return NSApp.isActive &&
        NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier == getpid();
}

- (void)pressed:(id)sender {
    // Observe the actual AppKit action. Do not override NSButton's AXPress
    // implementation or change its animation or delivery semantics.
    if (sender == self.toolbar && self.toolbar.syntheticBlue && self.modelApproval > 0)
        self.modelCallback = NSProcessInfo.processInfo.systemUptime;
    if (sender == self.lateKey) self.latePresses++;
    else self.presses++;
}

- (void)menuPressed:(id)sender {
    self.menuPresses++;
}

- (void)addKeypad {
    [self.window setContentSize:NSMakeSize(380, 425)];
    NSView *keys = [[NSView alloc] initWithFrame:NSMakeRect(10, 200, 360, 220)];
    keys.accessibilityElement = YES;
    keys.accessibilityRole = NSAccessibilityGroupRole;
    for (int i = 0; i < 24; i++) {
        NSRect frame = NSMakeRect((i % 4) * 90, (i / 4) * 30, 88, 28);
        NSButton *key = [[NSButton alloc] initWithFrame:frame];
        key.title = [NSString stringWithFormat:@"Key %d", i];
        key.target = self;
        key.action = @selector(pressed:);
        [keys addSubview:key];
    }
    // Keep the final key one level deeper than every other key. Its
    // breadth-first position does not depend on AppKit's sibling order.
    NSView *group = [[NSView alloc] initWithFrame:NSMakeRect(0, 184, 180, 32)];
    group.accessibilityElement = YES;
    group.accessibilityRole = NSAccessibilityGroupRole;
    self.lateKey = [[NSButton alloc] initWithFrame:group.bounds];
    self.lateKey.title = @"Late key";
    self.lateKey.target = self;
    self.lateKey.action = @selector(pressed:);
    [group addSubview:self.lateKey];
    [keys addSubview:group];
    [self.window.contentView addSubview:keys];
    NSAccessibilityPostNotification(self.window, NSAccessibilityLayoutChangedNotification);
}

- (void)addList {
    self.list = [[Viewport alloc] initWithFrame:NSMakeRect(185, 15, 180, 32)];
    for (int i = 0; i < 64; i++) {
        NSButton *offscreen = [[NSButton alloc] initWithFrame:NSMakeRect(0, -64 - i*32, 180, 32)];
        offscreen.title = @"private offscreen row";
        [self.list addSubview:offscreen];
    }
    NSView *group = [[NSView alloc] initWithFrame:self.list.bounds];
    group.accessibilityElement = YES;
    group.accessibilityRole = NSAccessibilityGroupRole;
    group.accessibilityIdentifier = @"private row A";
    self.list.button = [[ListButton alloc] initWithFrame:group.bounds];
    self.list.button.title = @"Row options";
    self.list.button.target = self;
    self.list.button.action = @selector(menuPressed:);
    [group addSubview:self.list.button];
    [self.list addSubview:group];
    [self.window.contentView addSubview:self.list];
}

- (SelectionEditor *)editorAt:(CGFloat)y {
    SelectionEditor *view = [[SelectionEditor alloc] initWithFrame:NSMakeRect(10, y, 360, 50)];
    view.richText = NO;
    view.editable = YES;
    view.selectable = YES;
    view.automaticSpellingCorrectionEnabled = NO;
    [self.window.contentView addSubview:view];
    return view;
}

- (void)prepareCard {
    self.window.animationBehavior = NSWindowAnimationBehaviorNone;
    NSRect display = NSScreen.screens.firstObject.frame;
    CGFloat unit = MAX(1, MAX(NSWidth(display), NSHeight(display)) / 1536);
    NSSize size = NSMakeSize(round(440 * unit), round(220 * unit));
    if (size.width > NSWidth(display) * 0.6 || size.height > NSHeight(display) * 0.6) exit(3);
    [self.window makeFirstResponder:nil];
    [self.toolbar removeFromSuperview];
    [self.window setContentSize:size];
    ModelCard *card = [[ModelCard alloc] initWithFrame:NSMakeRect(0, 0, size.width, size.height)];
    self.window.contentView = card;
    self.toolbar.syntheticBlue = YES;
    self.toolbar.title = @"Count taps";
    self.toolbar.frame = NSMakeRect(round(56 * unit), round(48 * unit),
                                    round(236 * unit), round(76 * unit));
    [card addSubview:self.toolbar];
    [self.window setFrameOrigin:NSMakePoint(round(NSWidth(display) * 0.40 - size.width / 2),
                                           round(NSHeight(display) * 0.43 - size.height / 2))];
    [card layoutSubtreeIfNeeded];
    [self.window displayIfNeeded];
}

- (NSData *)renderCard {
    // Render only our synthetic Editor content with AppKit. The display
    // contributes dimensions and a coordinate origin, never any pixels.
    NSView *card = self.window.contentView;
    if (![NSBundle.mainBundle.bundleIdentifier isEqual:@"org.realtimechat.axfixture"] ||
        ![card isMemberOfClass:ModelCard.class] || card.subviews.count != 1 ||
        card.subviews.firstObject != self.toolbar || !self.toolbar.syntheticBlue ||
        ![self.toolbar.title isEqual:@"Count taps"]) exit(3);
    NSRect display = NSScreen.screens.firstObject.frame;
    NSRect location = [self.window convertRectToScreen:[card convertRect:card.bounds toView:nil]];
    if (!NSContainsRect(display, location)) exit(3);
    NSBitmapImageRep *content = [card bitmapImageRepForCachingDisplayInRect:card.bounds];
    if (!content) exit(3);
    [card cacheDisplayInRect:card.bounds toBitmapImageRep:content];
    CGFloat scale = MIN(1, 1536 / MAX(NSWidth(display), NSHeight(display)));
    NSInteger width = floor(NSWidth(display) * scale), height = floor(NSHeight(display) * scale);
    if (width <= 0 || height <= 0 || width > 1536 || height > 1536) exit(3);
    NSBitmapImageRep *canvas = [[NSBitmapImageRep alloc]
        initWithBitmapDataPlanes:NULL pixelsWide:width pixelsHigh:height bitsPerSample:8
        samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace
        bytesPerRow:0 bitsPerPixel:0];
    NSGraphicsContext *ctx = [NSGraphicsContext graphicsContextWithBitmapImageRep:canvas];
    if (!ctx) exit(3);
    [NSGraphicsContext saveGraphicsState];
    NSGraphicsContext.currentContext = ctx;
    [[NSColor colorWithSRGBRed:0.87 green:0.90 blue:0.94 alpha:1] setFill];
    NSRectFill(NSMakeRect(0, 0, width, height));
    CGFloat sx = width / NSWidth(display), sy = height / NSHeight(display);
    NSRect rect = NSMakeRect((NSMinX(location) - NSMinX(display)) * sx,
                             (NSMinY(location) - NSMinY(display)) * sy,
                             NSWidth(location) * sx, NSHeight(location) * sy);
    BOOL drawn = [content drawInRect:rect];
    [NSGraphicsContext restoreGraphicsState];
    if (!drawn) exit(3);
    NSData *jpeg = [canvas representationUsingType:NSBitmapImageFileTypeJPEG
                                        properties:@{ NSImageCompressionFactor: @0.88 }];
    if (!jpeg.length || jpeg.length > 360 * 1024) exit(3);
    return jpeg;
}

- (BOOL)hasPanelButton {
    NSView *content = self.window.contentView;
    if (self.toolbar.superview != content) return NO;
    if (self.toolbar.syntheticBlue) {
        return [content isMemberOfClass:ModelCard.class] && content.subviews.count == 1 &&
            [self.toolbar.title isEqual:@"Count taps"];
    }
    return self.first.superview == content && self.other.superview == content &&
        [self.toolbar.title isEqual:@"Count press"];
}

- (void)command:(NSString *)op {
    if ([op isEqual:@"return-focus"]) {
        // Only the active fixture can yield. Nothing supplied over the
        // private pipe can choose a PID, app, document or window.
        BOOL ok = [self previousStillRunning] && [self holdsFocus] &&
            [self.previous activateWithOptions:0];
        puts(ok ? "returned" : "refused");
        fflush(stdout);
        return;
    } else if ([op isEqual:@"allow-minimize"]) {
        if (!self.previous || ![self holdsFocus] || !self.window.isKeyWindow) exit(2);
        self.window.styleMask |= NSWindowStyleMaskMiniaturizable;
    } else if ([op isEqual:@"reset"]) {
        self.first.readsUntilSelection = 0;
        self.window.armAfterDocumentRead = NO;
        self.window.switchOnButtonCheck = NO;
        self.window.documentID = @"file:///rt-ax-test/A";
        [self.window makeFirstResponder:self.first];
        for (NSTextView *view in @[self.first, self.other]) {
            view.string = @"A🙂B";
            view.selectedRange = NSMakeRange(3, 0);
        }
    } else if ([op isEqual:@"document"]) {
        self.window.documentID = @"file:///rt-ax-test/B";
    } else if ([op isEqual:@"peer"]) {
        // Same owner, title, document and size, a different native window.
        // Never reactivate a background application or use a user window.
        if (self.peer || ![self holdsFocus] || !self.window.isKeyWindow ||
            ![NSBundle.mainBundle.bundleIdentifier isEqual:@"org.realtimechat.axfixture"]) exit(2);
        NSRect content = [self.window contentRectForFrameRect:self.window.frame];
        self.peer = [[DocumentWindow alloc] initWithContentRect:NSOffsetRect(content, 52, -32)
                                                     styleMask:NSWindowStyleMaskTitled
                                                       backing:NSBackingStoreBuffered defer:NO];
        self.peer.animationBehavior = NSWindowAnimationBehaviorNone;
        self.peer.title = self.window.title;
        self.peer.documentID = self.window.documentID;
        if (![self holdsFocus]) exit(2);
        [self.peer makeKeyAndOrderFront:nil];
        [self.peer displayIfNeeded];
        if (!self.peer.isKeyWindow || self.window.isKeyWindow) exit(2);
    } else if ([op isEqual:@"panel"]) {
        self.window.animationBehavior = NSWindowAnimationBehaviorNone;
        [self.window center];
    } else if ([op isEqual:@"model-card"]) {
        [self prepareCard];
    } else if ([op isEqual:@"model-panel"]) {
        // Only raise our already active, frontmost, key fixture window.
        // Never reactivate a background process or change any window level.
        if (![NSBundle.mainBundle.bundleIdentifier isEqual:@"org.realtimechat.axfixture.cover"] ||
            ![self hasPanelButton]) exit(3);
        BOOL active = NSApp.isActive && self.window.isKeyWindow &&
            NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier == getpid();
        if (active) {
            [self.window orderFront:nil];
            [self.window displayIfNeeded];
        }
        printf("{\"pid\":%d,\"bundle\":\"org.realtimechat.axfixture.cover\",\"panel\":%ld}\n",
               getpid(), active ? (long)self.window.windowNumber : 0L);
        fflush(stdout);
        return;
    } else if ([op isEqual:@"model-geometry"] || [op hasPrefix:@"model-offset "]) {
        if (![self hasPanelButton]) exit(3);
        NSScreen *main = NSScreen.screens.firstObject;
        if ([op hasPrefix:@"model-offset "]) {
            // Only the private parent pipe can request this single fixture
            // placement. Positive vertical offsets are down in Quartz.
            int dx, dy;
            char extra;
            if (sscanf(op.UTF8String, "model-offset %6d %6d%c", &dx, &dy, &extra) != 2) exit(3);
            NSRect moved = NSOffsetRect(self.window.frame, dx, -dy);
            if (!NSContainsRect(main.visibleFrame, moved)) exit(3);
            [self.window setFrame:moved display:YES animate:NO];
        }
        NSRect local = [self.toolbar convertRect:self.toolbar.bounds toView:nil];
        NSRect button = [self.window convertRectToScreen:local];
        NSRect usable = main.visibleFrame;
        CGFloat top = NSMaxY(main.frame);
        printf("{\"pid\":%d,\"bundle\":\"%s\",\"button\":[%f,%f,%f,%f],\"usable\":[%f,%f,%f,%f]}\n",
               getpid(), NSBundle.mainBundle.bundleIdentifier.UTF8String,
               NSMinX(button), top - NSMaxY(button), NSWidth(button), NSHeight(button),
               NSMinX(usable), top - NSMaxY(usable), NSWidth(usable), NSHeight(usable));
        fflush(stdout);
        return;
    } else if ([op isEqual:@"model-arm"] || [op isEqual:@"model-events"]) {
        if (![self.window.contentView isMemberOfClass:ModelCard.class] ||
            self.window.contentView.subviews.count != 1 ||
            self.toolbar.superview != self.window.contentView ||
            !self.toolbar.syntheticBlue || ![self.toolbar.title isEqual:@"Count taps"]) exit(3);
        if ([op isEqual:@"model-arm"]) {
            if (![NSBundle.mainBundle.bundleIdentifier isEqual:@"org.realtimechat.axfixture"]) exit(3);
            self.modelApproval = NSProcessInfo.processInfo.systemUptime;
            self.modelCallback = 0;
        }
        // No text or window properties leave the test process. The counter
        // is cumulative and cannot be reset between consecutive approvals.
        long long us = self.modelCallback > 0 ?
            llround((self.modelCallback - self.modelApproval) * 1000000.0) : -1;
        printf("{\"pid\":%d,\"bundle\":\"%s\",\"presses\":%lu,\"other\":%lu,\"callback_us\":%lld}\n",
               getpid(), NSBundle.mainBundle.bundleIdentifier.UTF8String,
               (unsigned long)self.presses, (unsigned long)(self.latePresses + self.menuPresses), us);
        fflush(stdout);
        return;
    } else if ([op isEqual:@"model-jpeg"]) {
        NSData *jpeg = [self renderCard];
        printf("{\"pid\":%d,\"bundle\":\"org.realtimechat.axfixture\",\"jpeg\":\"%s\"}\n",
               getpid(), [jpeg base64EncodedStringWithOptions:0].UTF8String);
        fflush(stdout);
        return;
    } else if ([op isEqual:@"shift-button"] || [op isEqual:@"restore-button"]) {
        [self.toolbar setFrameOrigin:NSMakePoint([op isEqual:@"shift-button"] ? 18 : 10, 15)];
        NSAccessibilityPostNotification(self.toolbar, NSAccessibilityMovedNotification);
    } else if ([op isEqual:@"switch-on-check"]) {
        self.window.armAfterDocumentRead = YES;
    } else if ([op isEqual:@"select-on-check"]) {
        // The first read is commit's reservation check, the second is
        // its last caret check just before setting AXSelectedText.
        self.first.readsUntilSelection = 2;
    } else if ([op isEqual:@"caret"]) {
        self.first.selectedRange = NSMakeRange(1, 0);
    } else if ([op isEqual:@"select"]) {
        self.first.selectedRange = NSMakeRange(1, 2);
    } else if ([op isEqual:@"edit"]) {
        self.first.string = @"Z🙂B";
        self.first.selectedRange = NSMakeRange(3, 0);
    } else if ([op isEqual:@"focus"]) {
        [self.window makeFirstResponder:self.other];
        self.other.selectedRange = NSMakeRange(3, 0);
    } else if ([op isEqual:@"list"]) {
        [self addList];
    } else if ([op isEqual:@"keypad"]) {
        [self addKeypad];
    } else if ([op isEqual:@"duplicate"]) {
        self.lateKey.title = self.toolbar.title;
        NSAccessibilityPostNotification(self.lateKey, NSAccessibilityTitleChangedNotification);
    } else if ([op isEqual:@"scroll-out"] || [op isEqual:@"scroll-in"]) {
        self.list.scrolledAway = [op isEqual:@"scroll-out"];
        NSAccessibilityPostNotification(self.list, NSAccessibilityLayoutChangedNotification);
    } else if ([op isEqual:@"rebind"]) {
        // Reuse the same views and label for the next item in the data source.
        self.list.button.superview.accessibilityIdentifier = @"private row B";
    } else if ([op isEqual:@"rebind-button"]) {
        self.toolbar.accessibilityIdentifier = @"private button B";
    } else if ([op isEqual:@"popup"]) {
        self.list.button.popup = YES;
        NSAccessibilityPostNotification(self.list, NSAccessibilityLayoutChangedNotification);
    } else if (![op isEqual:@"read"] && ![op isEqual:@"activation"] && ![op isEqual:@"point"]) {
        exit(2);
    }
    // Read from the two views, not AX. Respond only after the main-thread change.
    NSRange range = self.first.selectedRange;
    NSDictionary *snapshot = @{
        @"pid": @(getpid()), @"bundle": NSBundle.mainBundle.bundleIdentifier ?: @"",
        @"document": self.window.documentID, @"presses": @(self.presses),
        @"menus": @(self.menuPresses), @"late": @(self.latePresses),
        @"first": self.first.string, @"other": self.other.string,
        @"range": @[@(range.location), @(range.length)],
        @"focus": @(self.window.firstResponder == self.first ? 1 :
                    self.window.firstResponder == self.other ? 2 : 0)
    };
    if ([op isEqual:@"point"]) {
        NSRect local = [self.toolbar convertRect:self.toolbar.bounds toView:nil];
        NSRect button = [self.window convertRectToScreen:local];
        NSRect display = NSScreen.screens.firstObject.frame;
        snapshot = @{
            @"pid": @(getpid()), @"bundle": NSBundle.mainBundle.bundleIdentifier ?: @"",
            @"x": @(lround(1000 * NSMidX(button) / NSWidth(display))),
            @"y": @(lround(1000 * (1 - NSMidY(button) / NSHeight(display))))
        };
    } else if ([op isEqual:@"activation"]) {
        // Only report this child's activation. Never return another app's ID.
        NSRunningApplication *front = NSWorkspace.sharedWorkspace.frontmostApplication;
        snapshot = @{
            @"pid": @(getpid()), @"bundle": NSBundle.mainBundle.bundleIdentifier ?: @"",
            @"active": @(NSApp.isActive), @"key": @(self.window.isKeyWindow),
            @"minimized": @(self.window.isMiniaturized),
            @"front": @((BOOL)(front.processIdentifier == getpid()))
        };
    }
    NSData *json = [NSJSONSerialization dataWithJSONObject:snapshot options:0 error:NULL];
    fwrite(json.bytes, 1, json.length, stdout);
    putchar('\n');
    fflush(stdout);
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    NSWindow.allowsAutomaticWindowTabbing = NO;
    self.window = [[DocumentWindow alloc] initWithContentRect:NSMakeRect(0, 0, 380, 200)
                                                   styleMask:NSWindowStyleMaskTitled
                                                     backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"Disposable AX test";
    self.first = [self editorAt:135];
    self.other = [self editorAt:75];
    ToolbarButton *button = [[ToolbarButton alloc] initWithFrame:NSMakeRect(10, 15, 160, 32)];
    self.toolbar = button;
    button.accessibilityIdentifier = @"private button A";
    button.title = @"Count press";
    button.target = self;
    button.action = @selector(pressed:);
    [self.window.contentView addSubview:button];
    [self.window center];
    // Leave both windows partly visible even when the cover is in front.
    if ([NSBundle.mainBundle.bundleIdentifier hasSuffix:@".cover"]) {
        NSPoint origin = self.window.frame.origin;
        origin.x += 80;
        [self.window setFrameOrigin:origin];
    }
    if (self.previous && (![self previousStillRunning] ||
        (![self holdsFocus] && ![NSWorkspace.sharedWorkspace.frontmostApplication
            isEqual:self.previous]))) {
        fputs("Fixture refused handoff before showing its window\n", stderr);
        exit(4);
    }
    [self.window makeKeyAndOrderFront:nil];
    if (!self.previous || ![self holdsFocus]) {
        if (self.previous && ![NSWorkspace.sharedWorkspace.frontmostApplication
            isEqual:self.previous]) {
            fputs("Fixture lost focus before activation\n", stderr);
            exit(4);
        }
        [NSApp activateIgnoringOtherApps:YES];
    }

    // Use a private pipe, never a socket, file, clipboard or synthetic key.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        char line[32];
        while (fgets(line, sizeof line, stdin)) {
            @autoreleasepool {
                NSString *op = [[NSString stringWithUTF8String:line]
                    stringByTrimmingCharactersInSet:NSCharacterSet.newlineCharacterSet];
                dispatch_sync(dispatch_get_main_queue(), ^{ [self command:op]; });
            }
        }
        dispatch_async(dispatch_get_main_queue(), ^{ [NSApp terminate:nil]; });
    });
}
@end

int main(void) {
    @autoreleasepool {
        Fixture *fixture __attribute__((objc_precise_lifetime)) = [Fixture new];
        const char *expected = getenv("RT_AX_EXPECT_FRONT");
        if (expected) {
            fixture.previous = NSWorkspace.sharedWorkspace.frontmostApplication;
            fixture.previousLaunch = processStart(fixture.previous.processIdentifier);
            if (fixture.previous.processIdentifier != strtol(expected, NULL, 10)) {
                fputs("Fixture foreground changed at startup\n", stderr);
                return 4;
            }
            if (![fixture previousStillRunning]) {
                fputs(fixture.previousLaunch ? "Fixture original app unavailable\n" :
                    "Fixture cannot read original process start\n", stderr);
                return 4;
            }
        }
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        NSApp.delegate = fixture;
        [NSApp run];
    }
    return 0;
}
