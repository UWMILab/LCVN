"""Algorithms package initialization with flash_attn compatibility shim."""


def patch_flash_attn_interface() -> None:
    """Ensure legacy _wrapped_flash_attn_* aliases exist on flash_attn_interface."""
    try:
        import flash_attn.flash_attn_interface as _fa

        for _old, _new in (
            ("_wrapped_flash_attn_forward", "_flash_attn_forward"),
            ("_wrapped_flash_attn_backward", "_flash_attn_backward"),
        ):
            if not hasattr(_fa, _old) and hasattr(_fa, _new):
                setattr(_fa, _old, getattr(_fa, _new))
    except ImportError:
        pass


patch_flash_attn_interface()
