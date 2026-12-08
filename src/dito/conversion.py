"""
This submodule provides functionality for the conversion of NumPy arrays to other formats and vice versa.
"""

import io

import cv2
import numpy as np

import dito.core
import dito.exceptions


#
# matplotlib
#


def fig_to_image(
    fig: "matplotlib.figure.Figure",  # noqa: F821
    size: tuple[int, int] = (800, 600),
    savefig_kwargs: dict | None = None,
) -> np.ndarray:
    """
    Convert a Matplotlib figure to a NumPy image array.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The Matplotlib figure to convert.
    size : 2-tuple of int, optional
        Desired output image size in pixels as (width, height). Default is (800, 600).
    savefig_kwargs : dict, optional
        Additional keyword arguments passed to `fig.savefig`. Can override default options.
        like facecolor or transparency.

    Returns
    -------
    numpy.ndarray
        Image array in HWC format (height, width, 3), with BGR channels.

    Notes
    -----
    Removes alpha channel from the saved PNG to avoid transparency artifacts,
    following known Matplotlib behavior (see issue #14339).

    Examples
    --------
    >>> (fig, ax) = plt.subplots()                  # doctest: +SKIP
    >>> ax.plot([0, 1], [0, 1])                     # doctest: +SKIP
    >>> image = fig_to_image(fig, size=(400, 300))  # doctest: +SKIP
    >>> image.shape                                 # doctest: +SKIP
    (300, 400, 3)                                   # doctest: +SKIP
    """

    # set figure size in pixels
    (width, height) = size
    dpi = width / fig.get_size_inches()[0]
    fig.set_size_inches(width / dpi, height / dpi)

    # save figure to buffer
    savefig_kwargs_merged = dict(
        facecolor="white",
        transparent=False,
    )
    if savefig_kwargs is not None:
        savefig_kwargs_merged.update(savefig_kwargs)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, **savefig_kwargs_merged)

    # read image from buffer
    buffer.seek(0)
    png_bytes = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(buf=png_bytes, flags=cv2.IMREAD_UNCHANGED)

    # remove alpha channel (see https://github.com/matplotlib/matplotlib/issues/14339)
    if (len(image.shape) == 3) and (image.shape[2] == 4):
        image = image[:, :, :3]

    return image


#
# PySide6
#


def to_PySide6_QPixmap_format(
    image: np.ndarray,
) -> "PySide6.QtGui.QImage.Format":  # noqa: F821
    """
    Determine the PySide6.QImage.Format which is compatible with the given image.

    Parameters
    ----------
    image : numpy.ndarray
        The input image.

    Returns
    -------
    PySide6.QtGui.QImage.Format
        The QImage.Format which is compatible with the given image.

    Raises
    ------
    ImportError
        If PySide6 is not installed.
    dito.exceptions.ConversionError
        If the given image cannot be converted to a compatible PySide6.QImage.Format.
    """
    import PySide6.QtGui

    dtype = image.dtype
    if dito.core.is_gray(image):
        if dtype == np.uint8:
            return PySide6.QtGui.QImage.Format_Grayscale8
        elif dtype == np.uint16:
            return PySide6.QtGui.QImage.Format_Grayscale16
        else:
            raise dito.exceptions.ConversionError(
                f"Conversion of grayscale image with dtype '{dtype}' to QPixmap is not supported"
            )

    elif dito.core.is_color(image):
        if dtype == np.uint8:
            return PySide6.QtGui.QImage.Format_BGR888
        else:
            raise dito.exceptions.ConversionError(
                f"Conversion of color image with dtype '{dtype}' to QPixmap is not supported"
            )

    else:
        raise dito.exceptions.ConversionError(
            f"Conversion image with shape {image.shape} to QPixmap is not supported"
        )


def to_PySide6_QImage(
    image: np.ndarray,
) -> "PySide6.QtGui.QImage":  # noqa: F821
    """
    Convert a numpy image to PySide6.QtGui.QImage.

    Parameters
    ----------
    image : numpy.ndarray
        The input image.

    Returns
    -------
    PySide6.QtGui.QImage
        The QImage representation of the input image.

    Raises
    ------
    ImportError
        If PySide6 is not installed.
    """
    import PySide6.QtGui

    return PySide6.QtGui.QImage(
        np.require(image, requirements="C"),
        image.shape[1],
        image.shape[0],
        to_PySide6_QPixmap_format(image),
    )


def to_PySide6_QPixmap(
    image: np.ndarray,
) -> "PySide6.QtGui.QPixmap":  # noqa: F821
    """
    Convert a numpy.ndimage to PySide6.QtGui.QPixmap.

    Parameters
    ----------
    image : numpy.ndarray
        The input image.

    Returns
    -------
    PySide6.QtGui.QPixmap
        The QPixmap representation of the input image.

    Raises
    ------
    ImportError
        If PySide6 is not installed.
    """
    import PySide6.QtGui

    q_image = to_PySide6_QImage(image)
    return PySide6.QtGui.QPixmap(q_image)


#
# PyTorch
#


def dcn(tensor: "torch.Tensor | np.ndarray") -> np.ndarray:  # noqa: F821
    """
    Convert a PyTorch tensor to a NumPy array via `.detach().cpu().numpy()` ("dcn").

    PyTorch is not imported by this function, so it is not required to be installed.
    NumPy arrays are returned unchanged (without copying), which allows to use this
    function for inputs that may be either tensors or arrays.

    Parameters
    ----------
    tensor : torch.Tensor or numpy.ndarray
        The tensor to convert.

    Returns
    -------
    numpy.ndarray
        The NumPy array representation of the tensor. For tensors on the CPU, it shares
        its memory with the tensor.

    Raises
    ------
    TypeError
        If the given object is neither a NumPy array nor a PyTorch tensor.
    """
    if isinstance(tensor, np.ndarray):
        return tensor

    # check explicitly (instead of letting the attribute access fail) for a clear error
    if not all(hasattr(tensor, name) for name in ("detach", "cpu", "numpy")):
        raise TypeError(
            f"Argument 'tensor' must be a PyTorch tensor or a NumPy array, but is '{type(tensor)}'"
        )
    return tensor.detach().cpu().numpy()
