# SPDX-License-Identifier: Apache-2.0

"""Win32 operations used by the native Windows CLI and its file stores."""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contextlib import ExitStack
    from pathlib import Path

if sys.platform == "win32":
    import msvcrt
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _LOCKFILE_FAIL_IMMEDIATELY = 1
    _LOCKFILE_EXCLUSIVE_LOCK = 2
    _ERROR_LOCK_VIOLATION = 33
    _ERROR_INVALID_PARAMETER = 87
    _SYNCHRONIZE = 0x00100000
    _WAIT_OBJECT_0 = 0
    _MAX_PID = 0xFFFFFFFF

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD),
            ("load", wintypes.DWORD),
            ("physical", ctypes.c_ulonglong),
            ("available", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong),
            ("available_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("extended_virtual", ctypes.c_ulonglong),
        ]

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("internal", ctypes.c_size_t),
            ("internal_high", ctypes.c_size_t),
            ("offset", wintypes.DWORD),
            ("offset_high", wintypes.DWORD),
            ("event", wintypes.HANDLE),
        ]

    _kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatus)]
    _kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
    _kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel.OpenProcess.restype = wintypes.HANDLE
    _kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel.WaitForSingleObject.restype = wintypes.DWORD
    _kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel.CloseHandle.restype = wintypes.BOOL
    _kernel.LockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _kernel.LockFileEx.restype = wintypes.BOOL
    _kernel.UnlockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _kernel.UnlockFileEx.restype = wintypes.BOOL

    def host_memory() -> tuple[int, int]:
        """Return total and available physical RAM in bytes."""
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not _kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(status.physical), int(status.available)

    def process_alive(pid: int) -> bool:
        """A signaled process has exited. Access denial leaves the owner unknown."""
        if not 0 < pid <= _MAX_PID:
            return False
        handle = _kernel.OpenProcess(_SYNCHRONIZE, 0, pid)
        if not handle:
            return ctypes.get_last_error() != _ERROR_INVALID_PARAMETER
        try:
            return bool(_kernel.WaitForSingleObject(handle, 0) != _WAIT_OBJECT_0)
        finally:
            _kernel.CloseHandle(handle)

    def lock_range(fd: int, start: int, length: int, *, exclusive: bool, blocking: bool) -> None:
        """Lock an absolute byte range on a synchronous file handle, including past EOF."""
        flags = _LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0
        if not blocking:
            flags |= _LOCKFILE_FAIL_IMMEDIATELY
        position = _Overlapped(offset=start, offset_high=start >> 32)
        handle = msvcrt.get_osfhandle(fd)
        if not _kernel.LockFileEx(handle, flags, 0, length, 0, ctypes.byref(position)):
            error = ctypes.get_last_error()
            if error == _ERROR_LOCK_VIOLATION:
                raise BlockingIOError(errno.EAGAIN, "file range is locked")
            raise ctypes.WinError(error)

    def unlock_range(fd: int, start: int, length: int) -> None:
        """Release exactly the byte range acquired by lock_range."""
        position = _Overlapped(offset=start, offset_high=start >> 32)
        handle = msvcrt.get_osfhandle(fd)
        if not _kernel.UnlockFileEx(handle, 0, length, 0, ctypes.byref(position)):
            raise ctypes.WinError(ctypes.get_last_error())

    _FILE_READ_ATTRIBUTES = 0x80
    _GENERIC_READ = 0x80000000
    _FILE_SHARE_READ = 1
    _FILE_SHARE_WRITE = 2
    _FILE_SHARE_DELETE = 4
    _OPEN_EXISTING = 3
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    _FILE_ATTRIBUTE_TAG_INFO = 9
    _INVALID_HANDLE = ctypes.c_void_p(-1).value

    class _AttributeTag(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

    _kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.GetFileInformationByHandleEx.argtypes = [
        wintypes.HANDLE,
        wintypes.INT,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL

    def _verify(handle: int, path: Path, *, directory: bool) -> None:
        info = _AttributeTag()
        if not _kernel.GetFileInformationByHandleEx(
            handle, _FILE_ATTRIBUTE_TAG_INFO, ctypes.byref(info), ctypes.sizeof(info)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or (
            bool(info.attributes & stat.FILE_ATTRIBUTE_DIRECTORY) != directory
        ):
            msg = f"unexpected source type or reparse point: {path}"
            raise PermissionError(msg)

    def _open(path: Path, *, directory: bool) -> int:
        """Open the final component itself. Directory handles exclude rename and reparse writes."""
        flags = _FILE_FLAG_OPEN_REPARSE_POINT
        if directory:
            flags |= _FILE_FLAG_BACKUP_SEMANTICS
        access = _FILE_READ_ATTRIBUTES if directory else _GENERIC_READ
        sharing = _FILE_SHARE_READ
        if not directory:
            sharing |= _FILE_SHARE_WRITE | _FILE_SHARE_DELETE
        handle = _kernel.CreateFileW(str(path), access, sharing, None, _OPEN_EXISTING, flags, None)
        if handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            _verify(handle, path, directory=directory)
            return int(handle)
        except BaseException:
            _kernel.CloseHandle(handle)
            raise

    def open_regular(path: Path) -> int:
        """The caller holds the parent open, and owns the returned binary descriptor."""
        handle = _open(path, directory=False)
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _kernel.CloseHandle(handle)
            raise

    def pin_parents(path: Path, stack: ExitStack) -> None:
        """Keep every verified directory open until all reads of the source have finished."""
        if os.path.isreserved(path) or path.drive.startswith(("\\\\?\\", "\\\\.\\")):
            msg = f"reserved Windows source path: {path}"
            raise PermissionError(msg)
        for parent in reversed(path.parents):
            handle = _open(parent, directory=True)
            stack.callback(_kernel.CloseHandle, handle)

    _FILE_RENAME_INFO_EX = 22
    _REPLACE_IF_EXISTS = 0x01
    _POSIX_SEMANTICS = 0x02
    _IGNORE_READONLY_ATTRIBUTE = 0x40
    _DELETE = 0x00010000

    _kernel.SetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        wintypes.INT,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel.SetFileInformationByHandle.restype = wintypes.BOOL

    class _RenameInfo(ctypes.Structure):
        _fields_ = [
            ("flags", wintypes.DWORD),
            ("root", wintypes.HANDLE),
            ("length", wintypes.DWORD),
            ("name", wintypes.WCHAR * 1),
        ]

    def replace_readonly(source: Path, destination: Path) -> None:
        """Replace a read-only file while existing share-delete handles keep the old snapshot."""
        name = str(destination.absolute()).encode("utf-16-le")
        size = ctypes.sizeof(_RenameInfo) + len(name)
        buffer = ctypes.create_string_buffer(size)
        info = _RenameInfo.from_buffer(buffer)
        info.flags = _REPLACE_IF_EXISTS | _POSIX_SEMANTICS | _IGNORE_READONLY_ATTRIBUTE
        info.length = len(name)
        ctypes.memmove(ctypes.addressof(info) + _RenameInfo.name.offset, name, len(name))
        handle = _kernel.CreateFileW(
            str(source),
            _DELETE,
            _FILE_SHARE_READ | _FILE_SHARE_DELETE,
            None,
            _OPEN_EXISTING,
            _FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
        if handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not _kernel.SetFileInformationByHandle(handle, _FILE_RENAME_INFO_EX, buffer, size):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _kernel.CloseHandle(handle)
