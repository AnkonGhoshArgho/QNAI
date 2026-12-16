from .cli import main


try:
    raise SystemExit(main())
except ValueError as error:
    raise SystemExit(str(error)) from error
