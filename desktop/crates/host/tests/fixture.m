// Disposable AppKit target. The test controls the document URL and can
// switch it during an AXEnabled read. Editing, ownership and AXPress use AppKit.
#import <AppKit/AppKit.h>
#import <dispatch/dispatch.h>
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
@end

@implementation ToolbarButton
- (BOOL)isAccessibilityEnabled {
    DocumentWindow *window = (DocumentWindow *)self.window;
    if (window.switchOnButtonCheck) {
        window.switchOnButtonCheck = NO;
        window.documentID = @"file:///rt-ax-test/B";
    }
    return [super isAccessibilityEnabled];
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

@interface Fixture : NSObject <NSApplicationDelegate>
@property(strong) DocumentWindow *window;
@property(strong) SelectionEditor *first;
@property(strong) SelectionEditor *other;
@property(strong) ToolbarButton *toolbar;
@property(strong) Viewport *list;
@property(strong) NSButton *lateKey;
@property NSUInteger presses;
@property NSUInteger menuPresses;
@property NSUInteger latePresses;
@end

@implementation Fixture
- (void)pressed:(id)sender {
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

- (void)command:(NSString *)op {
    if ([op isEqual:@"reset"]) {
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
    } else if (![op isEqual:@"read"] && ![op isEqual:@"activation"]) {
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
    if ([op isEqual:@"activation"]) {
        // Only report this child's activation. Never return another app's ID.
        NSRunningApplication *front = NSWorkspace.sharedWorkspace.frontmostApplication;
        snapshot = @{
            @"pid": @(getpid()), @"bundle": NSBundle.mainBundle.bundleIdentifier ?: @"",
            @"active": @(NSApp.isActive), @"key": @(self.window.isKeyWindow),
            @"front": @(front.processIdentifier == getpid())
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
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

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
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        Fixture *fixture __attribute__((objc_precise_lifetime)) = [Fixture new];
        NSApp.delegate = fixture;
        [NSApp run];
    }
    return 0;
}
