"""Gedit 44 plugin installed only under controls-keypad.sh's temporary XDG_DATA_HOME."""
import os
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gedit", "3.0")
from gi.repository import Gedit, GLib, GObject, Gtk


class Keypad(GObject.Object, Gedit.WindowActivatable):
    window = GObject.Property(type=Gedit.Window)

    def do_activate(self):
        if os.environ.get("RT_TEST_KEYPAD") != "1":
            return
        self.log = Path.home() / "keypad.log"
        root = self.window.get_child()
        while isinstance(root, Gtk.Bin):
            root = root.get_child()
        assert isinstance(root, Gtk.Box), "Expected a Gedit 44 layout"
        self.pad = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.pad.pack_start(self.key("Amber"), False, False, 0)
        grid = Gtk.Grid(column_homogeneous=True)
        for i in range(24):
            grid.attach(self.key(f"Keypad {i}"), i % 6, i // 6, 1, 1)
        # AT-SPI visits siblings in toolkit order. Depth ensures Amber is
        # early and Cobalt follows all 24 grid keys regardless of that order.
        nested = Gtk.Box()
        self.late = self.key("Cobalt")
        nested.pack_start(self.late, True, True, 0)
        grid.attach(nested, 0, 4, 6, 1)
        self.pad.pack_start(grid, False, False, 0)
        root.pack_start(self.pad, False, False, 0)
        root.reorder_child(self.pad, 0)
        self.window.resize(1000, 740)
        self.pad.show_all()
        GLib.idle_add(self.ready)

    def ready(self):
        self.log.write_text(f"{os.getpid()}\n")
        return GLib.SOURCE_REMOVE

    def key(self, label):
        button = Gtk.Button(label=label)
        button.connect("clicked", self.clicked, label)
        return button

    def clicked(self, button, original):
        # Independent GTK receipt. The exact same late object becomes a
        # duplicate of the early key only after its first actual activation.
        if button is self.late:
            button.set_label("Amber")
            button.get_accessible().set_name("Amber")
        with self.log.open("a") as log:
            print(original, file=log)

    def do_deactivate(self):
        if hasattr(self, "pad"):
            self.pad.destroy()

    def do_update_state(self):
        pass
