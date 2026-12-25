"""Shared initial window size options for the pytinyopengl3 demos."""

import argparse


def positive_pixels(value):
    try:
        pixels = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("screen size must be a positive integer") from exc
    if pixels < 1:
        raise argparse.ArgumentTypeError("screen size must be a positive integer")
    return pixels


class _ScreenSize(argparse.Action):
    """Stores the size and notes that it was given: only a default size is enlarged for Newton's viewer."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.screen_size_given = True


def add_arguments(parser, width=1024, height=768, *, height_alias=True):
    parser.add_argument("--screen-width", "--width", dest="screen_width", type=positive_pixels,
                        default=width, metavar="PIXELS", action=_ScreenSize,
                        help=f"initial viewer window width (default {width}, with --viewer newton three times "
                             f"that, fitted to the screen); video uses the rendered size")
    height_flags = ("--screen-height", "--height") if height_alias else ("--screen-height",)
    parser.add_argument(*height_flags, dest="screen_height", type=positive_pixels,
                        default=height, metavar="PIXELS", action=_ScreenSize,
                        help=f"initial viewer window height (default {height}, with --viewer newton three times "
                             f"that, fitted to the screen); video uses the rendered size")


def window_kwargs(args, width=1024, height=768):
    """Also support callers that construct a viewer without parsed CLI args. With --viewer newton a default size
    is enlarged (newton_viewer.window_size()); a size given on the command line is kept."""
    width, height = getattr(args, "screen_width", width), getattr(args, "screen_height", height)
    if getattr(args, "viewer", None) == "newton" and not getattr(args, "screen_size_given", False):
        import newton_viewer
        width, height = newton_viewer.window_size(width, height)
    return dict(width=width, height=height)
