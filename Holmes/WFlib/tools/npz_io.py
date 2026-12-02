import contextlib
import errno
import os
import shutil
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_LOCAL_FILE_HEADER = struct.Struct("<4s5H3L2H")


@dataclass(frozen=True)
class ArrayMetadata:
    shape: tuple
    dtype: np.dtype
    fortran_order: bool
    compressed: bool


def _member_info(npz_path, key):
    member_name = f"{key}.npy"
    with zipfile.ZipFile(npz_path, "r") as archive:
        try:
            return archive.getinfo(member_name)
        except KeyError as error:
            raise KeyError(
                f"NPZ member {member_name!r} does not exist"
            ) from error


def _read_npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    if version == (3, 0):
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f"Unsupported NPY version {version}")


def _stored_member_metadata(npz_path, info):
    with open(npz_path, "rb") as source:
        source.seek(info.header_offset)
        header = source.read(_LOCAL_FILE_HEADER.size)
        if len(header) != _LOCAL_FILE_HEADER.size:
            raise ValueError(
                f"Incomplete ZIP local header for {info.filename}"
            )
        fields = _LOCAL_FILE_HEADER.unpack(header)
        if fields[0] != b"PK\x03\x04":
            raise ValueError(
                f"Invalid ZIP local header for {info.filename}"
            )

        source.seek(fields[9] + fields[10], 1)
        shape, fortran_order, dtype = _read_npy_header(source)
        return source.tell(), shape, fortran_order, dtype


def read_member_metadata(npz_path, key):
    """Read an NPZ member's array metadata without materializing its values."""
    info = _member_info(npz_path, key)
    if info.compress_type == zipfile.ZIP_STORED:
        _, shape, fortran_order, dtype = _stored_member_metadata(
            npz_path,
            info,
        )
    else:
        with zipfile.ZipFile(npz_path, "r") as archive:
            with archive.open(info, "r") as stream:
                shape, fortran_order, dtype = _read_npy_header(stream)
    return ArrayMetadata(
        shape=tuple(shape),
        dtype=np.dtype(dtype),
        fortran_order=fortran_order,
        compressed=info.compress_type != zipfile.ZIP_STORED,
    )


def _close_memmap(array):
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()


@contextlib.contextmanager
def open_npz_memmap(npz_path, key, scratch_dir=None):
    """Yield an NPZ member as a read-only memmap without using large RAM."""
    info = _member_info(npz_path, key)
    if info.compress_type == zipfile.ZIP_STORED:
        offset, shape, fortran_order, dtype = _stored_member_metadata(
            npz_path,
            info,
        )
        array = np.memmap(
            npz_path,
            mode="r",
            dtype=dtype,
            offset=offset,
            shape=shape,
            order="F" if fortran_order else "C",
        )
        try:
            yield array
        finally:
            _close_memmap(array)
        return

    scratch_parent = (
        Path(scratch_dir)
        if scratch_dir is not None
        else Path(npz_path).resolve().parent
    )
    descriptor, scratch_path = tempfile.mkstemp(
        prefix=f"{Path(npz_path).name}.{key}.",
        suffix=".spooled.npy",
        dir=scratch_parent,
    )
    os.close(descriptor)
    array = None
    try:
        with zipfile.ZipFile(npz_path, "r") as archive:
            with archive.open(info, "r") as source:
                with open(scratch_path, "wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        array = np.load(
            scratch_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        yield array
    finally:
        if array is not None:
            _close_memmap(array)
        if os.path.exists(scratch_path):
            os.remove(scratch_path)


def _write_npy_header(stream, shape, dtype):
    np.lib.format.write_array_header_2_0(
        stream,
        {
            "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
            "fortran_order": False,
            "shape": tuple(shape),
        },
    )


def _write_member_rows(archive, name, shape, dtype, rows):
    if not shape:
        raise ValueError(f"{name} must have a sample dimension")
    expected_row_shape = tuple(shape[1:])
    iterator = iter(rows)
    with archive.open(name, "w", force_zip64=True) as stream:
        _write_npy_header(stream, shape, dtype)
        for index in range(shape[0]):
            try:
                row = next(iterator)
            except StopIteration as error:
                raise ValueError(
                    f"{name} row iterator stopped at {index}; "
                    f"expected {shape[0]} rows"
                ) from error
            array = np.asarray(row, dtype=dtype, order="C")
            if array.shape != expected_row_shape:
                raise ValueError(
                    f"{name} row {index} has shape {array.shape}; "
                    f"expected {expected_row_shape}"
                )
            stream.write(array.tobytes(order="C"))

        try:
            next(iterator)
        except StopIteration:
            return
        raise ValueError(
            f"{name} row iterator contains more than {shape[0]} rows"
        )


def write_npz_rows(
    output_path,
    x_shape,
    x_dtype,
    x_rows,
    y_shape,
    y_dtype,
    y_rows,
):
    """Atomically write X and y NPY members from bounded row iterators."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f"{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(descriptor)
    try:
        with zipfile.ZipFile(
            temporary_path,
            "w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            _write_member_rows(
                archive,
                "X.npy",
                tuple(x_shape),
                np.dtype(x_dtype),
                x_rows,
            )
            _write_member_rows(
                archive,
                "y.npy",
                tuple(y_shape),
                np.dtype(y_dtype),
                y_rows,
            )
        os.replace(temporary_path, output_path)
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise OSError(
                errno.ENOSPC,
                "Insufficient scratch disk space while writing "
                f"{output_path}",
            ) from error
        raise
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def validate_xy_npz(
    path,
    expected_x_shape=None,
    expected_y_shape=None,
):
    """Return whether an NPZ has readable X/y members with compatible shapes."""
    try:
        x_metadata = read_member_metadata(path, "X")
        y_metadata = read_member_metadata(path, "y")
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return False

    if not x_metadata.shape or not y_metadata.shape:
        return False
    if x_metadata.shape[0] != y_metadata.shape[0]:
        return False
    if (
        expected_x_shape is not None
        and x_metadata.shape != tuple(expected_x_shape)
    ):
        return False
    if (
        expected_y_shape is not None
        and y_metadata.shape != tuple(expected_y_shape)
    ):
        return False
    return True
