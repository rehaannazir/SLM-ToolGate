"""Read-only application services used by ToolGuard.

Every service delegates ML policy behavior to the frozen ``src/gate`` package
and never retrains, refits, or alters frozen research artifacts.
"""
