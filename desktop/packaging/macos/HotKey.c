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
    emergencyStop = stop;
    EventHotKeyID key = {'RTDS', 1};
    EventTypeSpec type = {kEventClassKeyboard, kEventHotKeyPressed};
    EventHotKeyRef registered;
    if (InstallApplicationEventHandler(handle, 1, &type, NULL, NULL) != noErr)
        return 0;
    return RegisterEventHotKey(kVK_ANSI_Period, cmdKey | controlKey, key,
                               GetApplicationEventTarget(), 0, &registered) == noErr;
}
