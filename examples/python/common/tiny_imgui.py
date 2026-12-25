"""Dear ImGui (imgui_bundle) overlay for a pytinyopengl3 window.

    ui = TinyImGui(app)                  # after TinyOpenGL3App + renderer.init()
    ui.new_frame(); imgui.button(...)    # widgets
    app.renderer.render_scene(); ui.render(); app.swap_buffer()

The window's own mouse/keyboard/wheel handlers (camera orbit, zoom) are kept and
called whenever ImGui does not want the event, so dragging over the 3D view still
moves the camera while clicks on a panel stay in the panel. A button pressed over
the view keeps going to the camera until it is released, even across a panel.
pytinyopengl3 keeps one set of global callbacks, so use one TinyImGui per process.
"""
import os
import sys
import time

from imgui_bundle import imgui

if sys.platform.startswith('linux'):
    os.environ.setdefault('PYOPENGL_PLATFORM', 'glx')


def _key_map(tiny):
    keys = {getattr(tiny, 'TINY_KEY_' + name): getattr(imgui.Key, key) for name, key in (
        ('TAB', 'tab'), ('LEFT_ARROW', 'left_arrow'), ('RIGHT_ARROW', 'right_arrow'), ('UP_ARROW', 'up_arrow'),
        ('DOWN_ARROW', 'down_arrow'), ('PAGE_UP', 'page_up'), ('PAGE_DOWN', 'page_down'), ('HOME', 'home'),
        ('END', 'end'), ('INSERT', 'insert'), ('DELETE', 'delete'), ('BACKSPACE', 'backspace'),
        ('SPACE', 'space'), ('ESCAPE', 'escape'), ('RETURN', 'enter'))}
    keys.update({ord(c): getattr(imgui.Key, c) for c in 'abcdefghijklmnopqrstuvwxyz'})
    keys.update({ord(c): getattr(imgui.Key, '_' + c) for c in '0123456789'})
    return keys


class TinyImGui:
    def __init__(self, app, tiny=None):
        if tiny is None:
            from example_viewer import tiny_viewer
            tiny = tiny_viewer()
        self.app, self.window, self.tiny = app, app.window, tiny
        if not hasattr(self.window, 'get_keyboard_callback'):
            raise RuntimeError('This pytinyopengl3 cannot chain input callbacks: rebuild it for ImGui support')
        self.context = imgui.create_context()
        imgui.set_current_context(self.context)
        self.io = imgui.get_io()
        self.io.set_ini_filename('')
        if not imgui.backends.opengl3_init('#version 330'):
            raise RuntimeError("ImGui's OpenGL3 backend could not load OpenGL")
        self.scale = 1.0
        self.keys = _key_map(tiny)
        self.modifiers = {getattr(tiny, 'TINY_KEY_' + name): getattr(imgui.Key, key) for name, key in (
            ('SHIFT', 'mod_shift'), ('CONTROL', 'mod_ctrl'), ('ALT', 'mod_alt'))}
        self.forwarded_buttons, self.forwarded_keys = set(), set()
        self.last_time = None
        self.closed = False
        self.previous = {}
        for name in ('keyboard', 'mouse_move', 'mouse_button', 'wheel'):
            self.previous[name] = getattr(self.window, f'get_{name}_callback')()
            getattr(self.window, f'set_{name}_callback')(getattr(self, '_' + name))

    def _forward(self, name, *args):
        callback = self.previous[name]
        if callback:
            callback(*args)

    def _mouse_move(self, x, y):
        self.io.add_mouse_pos_event(x, y)
        if self.forwarded_buttons or not self.io.want_capture_mouse:
            self._forward('mouse_move', x, y)

    def _mouse_button(self, button, state, x, y):
        self.io.add_mouse_pos_event(x, y)
        if 0 <= button < 3:
            self.io.add_mouse_button_event({1: 2, 2: 1}.get(button, button), bool(state))
        if state and not self.io.want_capture_mouse:
            self.forwarded_buttons.add(button)
            self._forward('mouse_button', button, state, x, y)
        elif not state and button in self.forwarded_buttons:
            self.forwarded_buttons.discard(button)
            self._forward('mouse_button', button, state, x, y)

    def _wheel(self, dx, dy):
        self.io.add_mouse_wheel_event(dx, dy)
        if not self.io.want_capture_mouse:
            self._forward('wheel', dx, dy)

    def _keyboard(self, key, state):
        down = bool(state)
        if key in self.modifiers:
            self.io.add_key_event(self.modifiers[key], down)
        elif key in self.keys:
            self.io.add_key_event(self.keys[key], down)
        if down and 32 <= key <= 126 and not (self.io.key_ctrl or self.io.key_alt):
            char = chr(key)
            if self.io.key_shift:
                char = dict(zip('`1234567890-=[]\\;\',./', '~!@#$%^&*()_+{}|:"<>?')).get(char, char.upper())
            self.io.add_input_character(ord(char))
        if down and not self.io.want_capture_keyboard:
            self.forwarded_keys.add(key)
            self._forward('keyboard', key, state)
        elif not down and key in self.forwarded_keys:
            self.forwarded_keys.discard(key)
            self._forward('keyboard', key, state)

    def px(self, pixels):
        """A hard-coded widget width or height in pixels, at the current UI scale."""
        return pixels * self.scale

    def set_scale(self, scale):
        """Scale the text and every style size (padding, spacing, rounding, grabs) by `scale`."""
        imgui.set_current_context(self.context)
        self.scale = scale = min(4.0, max(0.5, float(scale)))
        style = imgui.get_style()
        base = imgui.Style()
        base.scale_all_sizes(scale)
        keep = {'colors', 'font_scale_main', 'font_scale_dpi', 'font_size_base', 'alpha', 'disabled_alpha'}
        for name in dir(base):
            if name.startswith('_') or name in keep or callable(getattr(base, name)):
                continue
            try:
                setattr(style, name, getattr(base, name))
            except (AttributeError, TypeError):
                pass
        style.font_scale_main = scale

    @property
    def wants_mouse(self):
        return self.io.want_capture_mouse

    def new_frame(self):
        imgui.set_current_context(self.context)
        now = time.perf_counter()
        self.io.delta_time = max(now - self.last_time, 1e-6) if self.last_time else 1 / 60
        self.last_time = now
        scale = self.window.get_retina_scale() or 1.0
        self.io.display_size = imgui.ImVec2(max(1, self.window.get_width()), max(1, self.window.get_height()))
        self.io.display_framebuffer_scale = imgui.ImVec2(scale, scale)
        imgui.backends.opengl3_new_frame()
        imgui.new_frame()

    def render(self):
        imgui.set_current_context(self.context)
        imgui.render()
        imgui.backends.opengl3_render_draw_data(imgui.get_draw_data())

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        x, y = self.io.mouse_pos.x, self.io.mouse_pos.y
        for button in self.forwarded_buttons:
            self._forward('mouse_button', button, 0, x, y)
        for name, callback in self.previous.items():
            getattr(self.window, f'set_{name}_callback')(callback)
        imgui.set_current_context(self.context)
        imgui.backends.opengl3_shutdown()
        imgui.destroy_context(self.context)
