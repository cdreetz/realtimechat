#include <Carbon/Carbon.h>
#include "HotKey.h"

// Called on AppKit's main thread. Register a single system-wide accelerator.
// The application event handler is inert until we own that exact shortcut.
static EventHandlerRef handler;
static void (*emergencyStop)(void);
static OSStatus handle(EventHandlerCallRef next, EventRef event, void *unused) {
    EventHotKeyID key;
    if (!emergencyStop ||
        GetEventParameter(event, kEventParamDirectObject, typeEventHotKeyID,
                          NULL, sizeof(key), NULL, &key) != noErr ||
        key.signature != 'RTDS' || key.id != 1)
        return eventNotHandledErr;
    emergencyStop();
    return noErr;
}

int registerPanic(void (*stop)(void)) {
    if (!stop) return 0;
    if (emergencyStop) return emergencyStop == stop;
    EventHotKeyID key = {'RTDS', 1};
    EventTypeSpec type = {kEventClassKeyboard, kEventHotKeyPressed};
    EventHotKeyRef registered;
    if (!handler && InstallApplicationEventHandler(handle, 1, &type, NULL, &handler) != noErr) {
        handler = NULL;
        return 0;
    }
    // A nonexclusive registration can succeed while a different process
    // owns the exclusive shortcut and receives every key press.
    if (RegisterEventHotKey(kVK_ANSI_Period, cmdKey | controlKey, key,
                            GetApplicationEventTarget(), kEventHotKeyExclusive, &registered) != noErr) {
        return 0;
    }
    emergencyStop = stop;
    return 1;
}
