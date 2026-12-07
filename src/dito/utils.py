"""
This submodule provides utility functions.
"""

import collections
import datetime
import functools
import os
import pathlib
import tempfile

import cv2
import numpy as np


#
# OpenCV-related
#


def cv2_version() -> tuple[int, ...]:
    """
    Return the version number of OpenCV as a tuple of integers.

    Returns
    -------
    tuple of int
        The version number of OpenCV, as a tuple of three integers in the format
        (major, minor, patch).
    """
    return tuple(int(value) for value in cv2.__version__.split("."))


@functools.lru_cache(maxsize=None)
def _lookup_cv2_int_constant(full_name: str) -> int | None:
    """
    Return the value of the `cv2` attribute `full_name` if it is an `int`, and `None` otherwise.
    """
    value = getattr(cv2, full_name, None)
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def resolve_cv2_constant(value: int | str, prefix: str = "") -> int:
    """
    Resolve an OpenCV constant to its integer value.

    The constant can be given either as the integer value itself (e.g.,
    `cv2.INTER_LINEAR`) or as a case-insensitive string. A string is always
    resolved as `prefix + value`, i.e., either `value` contains the full name
    (e.g., `"inter_linear"` with `prefix=""`) or `value` contains the part after
    the prefix (e.g., `"linear"` with `prefix="INTER_"`). A prefix contained in
    `value` is not detected, i.e., `"inter_linear"` with `prefix="INTER_"` is
    resolved as `INTER_INTER_LINEAR` (and thus raises a `ValueError`).

    Integers are passed through without checking whether they belong to the
    category defined by `prefix`. This also allows bitwise combinations of
    constants, e.g., `cv2.THRESH_BINARY | cv2.THRESH_OTSU`.

    Parameters
    ----------
    value : int or str
        The constant, either as an integer or as a case-insensitive name.
    prefix : str, optional
        The prefix of the constant's name in `cv2` (e.g., `"INTER_"`). It is
        prepended to string values. Default is the empty string, i.e., `value`
        is interpreted as the full name.

    Returns
    -------
    int
        The integer value of the constant.

    Raises
    ------
    TypeError
        If `value` is neither an `int` nor a `str`.
    ValueError
        If `value` is a string which does not name an integer constant in `cv2`.

    Examples
    --------
    >>> resolve_cv2_constant(cv2.INTER_LINEAR) == cv2.INTER_LINEAR
    True
    >>> resolve_cv2_constant("inter_linear") == cv2.INTER_LINEAR
    True
    >>> resolve_cv2_constant("Linear", prefix="INTER_") == cv2.INTER_LINEAR
    True
    """
    if isinstance(value, bool):
        raise TypeError(f"Expected an int or a str for a cv2 constant, got {value!r}")

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, str):
        prefix = prefix.upper()
        full_name = prefix + value.strip().upper()
        resolved = _lookup_cv2_int_constant(full_name)
        if resolved is not None:
            return resolved

        message = f"Unknown cv2 constant '{full_name}'"
        if prefix and value.strip().upper().startswith(prefix):
            message += f" (value '{value}' must not contain the prefix '{prefix}')"
        elif prefix:
            valid_names = sorted(
                attr_name[len(prefix) :].lower()
                for attr_name in dir(cv2)
                if attr_name.startswith(prefix)
                and _lookup_cv2_int_constant(attr_name) is not None
            )
            if len(valid_names) > 0:
                message += f" (valid names for prefix '{prefix}': {', '.join(valid_names)})"
        raise ValueError(message)

    raise TypeError(
        f"Expected an int or a str for a cv2 constant, got {type(value).__name__}"
    )


def resolve_interpolation(value: int | str) -> int:
    """
    Resolve an interpolation method (`cv2.INTER_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, e.g., `"linear"`,
        `"cubic"`, `"area"`, `"nearest"`, `"lanczos4"`.

    Returns
    -------
    int
        The corresponding `cv2.INTER_*` value.

    Examples
    --------
    >>> resolve_interpolation("area") == cv2.INTER_AREA
    True
    """
    return resolve_cv2_constant(value=value, prefix="INTER_")


def resolve_border_mode(value: int | str) -> int:
    """
    Resolve a border mode (`cv2.BORDER_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, e.g., `"constant"`,
        `"replicate"`, `"reflect"`, `"reflect_101"`.

    Returns
    -------
    int
        The corresponding `cv2.BORDER_*` value.

    Examples
    --------
    >>> resolve_border_mode("reflect_101") == cv2.BORDER_REFLECT_101
    True
    """
    return resolve_cv2_constant(value=value, prefix="BORDER_")


def resolve_line_type(value: int | str) -> int:
    """
    Resolve a line type (`cv2.LINE_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, i.e., `"4"`, `"8"`,
        or `"aa"`.

    Returns
    -------
    int
        The corresponding `cv2.LINE_*` value.

    Examples
    --------
    >>> resolve_line_type("aa") == cv2.LINE_AA
    True
    """
    return resolve_cv2_constant(value=value, prefix="LINE_")


def resolve_thickness(value: int | str) -> int:
    """
    Resolve a line thickness to its integer value.

    Integers are returned unchanged. The only supported name is `"filled"`
    (`cv2.FILLED`), which indicates that a shape is to be filled.

    Parameters
    ----------
    value : int or str
        Either an integer or the case-insensitive string `"filled"`.

    Returns
    -------
    int
        The thickness.

    Raises
    ------
    ValueError
        If `value` is a string other than `"filled"`.

    Examples
    --------
    >>> resolve_thickness("filled") == cv2.FILLED
    True
    >>> resolve_thickness(3)
    3
    """
    if isinstance(value, str) and value.strip().upper() != "FILLED":
        raise ValueError(f"Unknown thickness '{value}' (the only valid name is 'filled')")
    return resolve_cv2_constant(value=value)


def resolve_color_code(value: int | str) -> int:
    """
    Resolve a color conversion code (`cv2.COLOR_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, e.g., `"bgr2gray"`,
        `"bgr2hsv"`, `"hsv2bgr"`.

    Returns
    -------
    int
        The corresponding `cv2.COLOR_*` value.

    Examples
    --------
    >>> resolve_color_code("bgr2gray") == cv2.COLOR_BGR2GRAY
    True
    """
    return resolve_cv2_constant(value=value, prefix="COLOR_")


def resolve_morph_op(value: int | str) -> int:
    """
    Resolve a morphological operation (`cv2.MORPH_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, e.g., `"erode"`,
        `"dilate"`, `"open"`, `"close"`, `"gradient"`, `"tophat"`, `"blackhat"`.

    Returns
    -------
    int
        The corresponding `cv2.MORPH_*` value.

    Examples
    --------
    >>> resolve_morph_op("dilate") == cv2.MORPH_DILATE
    True
    """
    return resolve_cv2_constant(value=value, prefix="MORPH_")


def resolve_morph_shape(value: int | str) -> int:
    """
    Resolve a morphological kernel shape (`cv2.MORPH_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, i.e., `"rect"`,
        `"cross"`, or `"ellipse"`.

    Returns
    -------
    int
        The corresponding `cv2.MORPH_*` value.

    Examples
    --------
    >>> resolve_morph_shape("ellipse") == cv2.MORPH_ELLIPSE
    True
    """
    return resolve_cv2_constant(value=value, prefix="MORPH_")


def resolve_colormap_id(value: int | str) -> int:
    """
    Resolve a builtin OpenCV colormap (`cv2.COLORMAP_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, e.g., `"jet"` or
        `"viridis"`.

    Returns
    -------
    int
        The corresponding `cv2.COLORMAP_*` value.

    Examples
    --------
    >>> resolve_colormap_id("jet") == cv2.COLORMAP_JET
    True
    """
    return resolve_cv2_constant(value=value, prefix="COLORMAP_")


def resolve_imread_flag(value: int | str) -> int:
    """
    Resolve an image reading flag (`cv2.IMREAD_*`) to its integer value.

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name, e.g., `"color"`,
        `"grayscale"`, `"unchanged"`, `"anydepth"`.

    Returns
    -------
    int
        The corresponding `cv2.IMREAD_*` value.

    Examples
    --------
    >>> resolve_imread_flag("unchanged") == cv2.IMREAD_UNCHANGED
    True
    """
    return resolve_cv2_constant(value=value, prefix="IMREAD_")


def resolve_imwrite_param(value: int | str) -> int:
    """
    Resolve an image writing parameter (`cv2.IMWRITE_*`) to its integer value.

    This covers both parameter keys (e.g., `"jpeg_quality"`) and symbolic
    parameter values (e.g., `"png_strategy_rle"`).

    Parameters
    ----------
    value : int or str
        Either the integer value or a case-insensitive name.

    Returns
    -------
    int
        The corresponding `cv2.IMWRITE_*` value.

    Examples
    --------
    >>> resolve_imwrite_param("jpeg_quality") == cv2.IMWRITE_JPEG_QUALITY
    True
    """
    return resolve_cv2_constant(value=value, prefix="IMWRITE_")


#
# checks
#


def get_validated_tuple(
    x: object,
    type_: type,
    count: int,
    min_value: object | None = None,
    max_value: object | None = None,
) -> tuple:
    """
    Validates and returns a tuple of scalars regarding type, element count and
    min/max values.

    The argument `x` can be either a scalar or a tuple/list of type `type_`. If
    `x` is a scalar, it is replicated `count` times. If `x` is a tuple/list, it
    must have exactly `count` elements. Additionally, each element of the
    resulting tuple is validated against the optional `min_value` and `max_value`
    constraints.

    Raises a `ValueError` if the validation fails.

    Parameters
    ----------
    x : any
        The input scalar or tuple/list to be validated.
    type_ : type
        The expected data type of the input.
    count : int
        The expected length of the resulting tuple.
    min_value : any, optional
        The minimum value for each element of the resulting tuple. Default is
        None.
    max_value : any, optional
        The maximum value for each element of the resulting tuple. Default is
        None.

    Returns
    -------
    tuple
        A tuple of `count` validated elements.

    Raises
    ------
    ValueError
        If the input does not meet the validation requirements.

    Examples
    --------
    >>> get_validated_tuple(x=2, type_=int, count=2)
    (2, 2)

    >>> get_validated_tuple(x=[0.0, 0.5, 1.0], type_=float, count=3)
    (0.0, 0.5, 1.0)
    """

    error_text = f"Argument must be a scalar or a {count}-tuple/list of type '{type_}' (min_value={min_value}, max_value={max_value})"

    # check tuple/list
    if isinstance(x, tuple):
        pass
    elif isinstance(x, list):
        x = tuple(x)
    elif isinstance(x, type_):
        x = (x,) * count
    else:
        raise ValueError(error_text)

    # check length
    if len(x) != count:
        raise ValueError(error_text)

    # check value ranges
    for value in x:
        if ((min_value is not None) and (value < min_value)) or (
            (max_value is not None) and (value > max_value)
        ):
            raise ValueError(error_text)

    return x


#
# number-related
#


def adaptive_round(number: int | float, digit_count: int = 4) -> int | float:
    """
    Rounds a number to the first `digit_count` digits after the appearance of
    the first non-zero digit.

    This function supports Python `float`s and `int`s as well as NumPy scalars
    of any type (e.g., `np.float32`, `np.uint8`, etc.).

    Parameters
    ----------
    number : int or float or numpy scalar
        The number to be rounded.
    digit_count : int, optional
        The number of digits to preserve after the first non-zero digit.
        Default is 4.

    Returns
    -------
    float or int or numpy scalar
        The rounded number.

    Examples
    --------
    >>> adaptive_round(123.456789, 4)
    123.5
    """

    with np.errstate(divide="ignore"):
        try:
            magnitude = np.floor(np.log10(np.abs(number)))
        except ValueError:
            magnitude = 0
    if not np.isfinite(magnitude):
        magnitude = 0

    round_digit_count = int(digit_count - magnitude - 1)
    return round(number, round_digit_count)


#
# file-related
#


def mkdir(dirname: str | pathlib.Path) -> None:
    """
    Create the given directory if it does not already exist.

    Parameters
    ----------
    dirname : str or pathlib.Path
        The path to the directory to be created.

    Returns
    -------
    None
    """
    if str(dirname) == "":
        return
    os.makedirs(dirname, exist_ok=True)


def get_temp_dir(prefix: str) -> tempfile.TemporaryDirectory:
    """
    Creates and returns temporary directory.

    The property `.name` holds the path. It can be deleted using the `.cleanup()` method.

    Parameters
    ----------
    prefix : str
        The prefix for the name of the temporary directory.

    Returns
    -------
    tempfile.TemporaryDirectory
        A temporary directory object that can be used to access and manipulate the created directory.
    """
    return tempfile.TemporaryDirectory(prefix=prefix)


def human_bytes(byte_count: int) -> str:
    """
    Formats a given `byte_count` into a human-readable string.

    Parameters
    ----------
    byte_count : int
        The number of bytes to be formatted.

    Returns
    -------
    str
        A string representing the `byte_count` in human-readable format.
        For example, "10.20 MiB".

    Example
    -------
    >>> human_bytes(128)
    '128 bytes'

    >>> human_bytes(1024)
    '1.00 KiB'

    >>> human_bytes(int(1e9))
    '953.67 MiB'
    """

    prefixes = collections.OrderedDict()
    prefixes["KiB"] = 1024.0**1
    prefixes["MiB"] = 1024.0**2
    prefixes["GiB"] = 1024.0**3

    count = byte_count
    unit = "bytes"
    for new_unit, new_scale in prefixes.items():
        new_count = byte_count / new_scale
        if new_count < 1.0:
            break
        else:
            count = new_count
            unit = new_unit

    if isinstance(count, int):
        # count is an integer -> use no decimal places
        return f"{count} {unit}"
    else:
        # count is a float -> use two decimal places
        return f"{count:.2f} {unit}"


def is_ascii(s: str) -> bool:
    """
    Returns `True` if the given string `s` only contains ASCII chars.

    This is needed because under Windows, OpenCV can't save or load images whose
    filenames contain non-ASCII characters.

    Parameters
    ----------
    s : str
        The string to check.

    Returns
    -------
    bool
        `True` if `s` contains only ASCII characters, and `False` otherwise.

    Example
    -------
    >>> is_ascii('abc')
    True

    >>> is_ascii('äbc')
    False

    >>> is_ascii('')
    True
    """
    try:
        s.encode("ascii")
    except UnicodeEncodeError:
        return False
    else:
        return True


#
# output-related
#


def now_str(
    mode: str = "compact",
    date: bool = True,
    time: bool = True,
    microtime: bool = True,
) -> str:
    """
    Return the current date and/or time as string in the specified format.

    Parameters
    ----------
    mode : str, optional
        Specifies the format of the date and time string to return. Possible values:
        - "compact": `yyyymmdd_HHMMSS_ffffff`
        - "readable": `yyyy-mm-dd__HH-MM-SS__ffffff`
        - "print": `yyyy-mm-dd HH:MM:SS.ffffff`
    date : bool, optional
        Whether to include the date in the returned string.
    time : bool, optional
        Whether to include the time in the returned string.
    microtime : bool, optional
        Whether to include microseconds in the returned string.

    Returns
    -------
    str
        A string representing the current date and/or time in the specified format.

    Raises
    ------
    ValueError
        If none of `date`, `time`, `microtime` are `True`.
    """

    # check arguments
    if not (date or time or microtime):
        raise ValueError("At least one of 'date', 'time', 'microtime' must be `True`")

    # select format string parts based on mode
    if mode == "compact":
        date_fmt = "%Y%m%d"
        time_sep = "_"
        time_fmt = "%H%M%S"
        micro_sep = "_"
        micro_fmt = "%f"
    elif mode == "readable":
        date_fmt = "%Y-%m-%d"
        time_sep = "__"
        time_fmt = "%H-%M-%S"
        micro_sep = "__"
        micro_fmt = "%f"
    elif mode == "print":
        date_fmt = "%Y-%m-%d"
        time_sep = " "
        time_fmt = "%H:%M:%S"
        micro_sep = "."
        micro_fmt = "%f"
    else:
        raise ValueError(f"Invalid mode '{mode}")

    # build final format string
    fmt = ""
    if date:
        fmt += date_fmt
    if time:
        if fmt != "":
            fmt += time_sep
        fmt += time_fmt
    if microtime:
        if fmt != "":
            fmt += micro_sep
        fmt += micro_fmt

    # return formatted date and/or time
    return datetime.datetime.now().strftime(fmt)


def ftable(rows: list[tuple], first_row_is_header: bool = False) -> str:
    """
    Format the data specified in `rows` as a table string.

    Parameters
    ----------
    rows : list of tuples
        The data rows to be formatted.
    first_row_is_header : bool, optional
        If `True`, the first row of `rows` is treated as header and is printed separately.

    Returns
    -------
    str
        A formatted table as a single string.
    """

    col_sep = "  "
    sep_symbol = "-"

    # count the max length for each column
    col_count = max(len(row) for row in rows)
    col_lengths = [0] * col_count
    for row in rows:
        for n_col in range(col_count):
            col_lengths[n_col] = max(col_lengths[n_col], len(str(row[n_col])))

    # the line at the top and bottom
    sep_line = col_sep.join(sep_symbol * col_length for col_length in col_lengths)

    # transform rows into lines
    lines = []
    lines.append(sep_line)
    for n_row, row in enumerate(rows):
        col_strs = []
        for col_length, col in zip(col_lengths, row):
            col_str = f"{{: <{col_length}}}".format(str(col))
            col_strs.append(col_str)
        lines.append(col_sep.join(col_strs))
        if first_row_is_header and (n_row == 0):
            lines.append(sep_line)
    lines.append(sep_line)

    # return table as single string
    return "\n".join(lines)


def ptable(
    rows: list[tuple],
    ftable_kwargs: dict | None = None,
    print_kwargs: dict | None = None,
) -> None:
    """
    Print the data specified in `rows` as table.

    Parameters
    ----------
    rows : list of tuples
        The data rows to be printed.
    ftable_kwargs : dict, optional
        Additional keyword arguments to be passed to `ftable`.
    print_kwargs : dict, optional
        Additional keyword arguments to be passed to the `print` function.

    Returns
    -------
    None
    """
    if ftable_kwargs is None:
        ftable_kwargs = {}
    if print_kwargs is None:
        print_kwargs = {}

    print(ftable(rows=rows, **ftable_kwargs), **print_kwargs)
