#include <Carbon/Carbon.h>
#include "HotKey.h"

// Register a single system-wide accelerator. Never install a keyboard monitor.
static void (*emergencyStop)(void);
static OSStatus handle(EventHandlerCallRef next, EventRef event, void *unused) {
    EventHotKeyID key;
    if (GetEventParameter(event, kEventParamDirectObject, typeEventHotKeyID,
                          NULL, sizeof(key), NULL, &key) != noErr ||
        key.signature != 'RTDS' || key.id != 1)
        return eventNotHandledErr;
    emergencyStop();
    return noErr;
}

int registerPanic(void (*stop)(void)) {
    EventHotKeyID key = {'RTDS', 1};
    EventTypeSpec type = {kEventClassKeyboard, kEventHotKeyPressed};
    EventHandlerRef handler;
    EventHotKeyRef registered;
    if (!stop || InstallApplicationEventHandler(handle, 1, &type, NULL, &handler) != noErr)
        return 0;
    // A nonexclusive registration can succeed while a different process
    // owns the exclusive shortcut and receives every key press.
    if (RegisterEventHotKey(kVK_ANSI_Period, cmdKey | controlKey, key,
                            GetApplicationEventTarget(), kEventHotKeyExclusive, &registered) != noErr) {
        RemoveEventHandler(handler);
        return 0;
    }
    emergencyStop = stop;
    return 1;
}
