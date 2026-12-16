from importlib.metadata import PackageNotFoundError, version

for _distribution in ("pydke", "pydesigner-dwi", "pydesigner"):
    try:
        __version__ = version(_distribution)
        break
    except PackageNotFoundError:
        continue
else:
    __version__ = "0+unknown"
