# Device files

`mobilerun device file list` lists a directory. `push` accepts a local file or
`--file-id` from the workspace. `pull` downloads a device file and `rm` deletes one
after confirmation. Transfer progress goes to stderr; paths and JSON stay on stdout.
`--dest` names a device directory; the source filename is appended. Without it, uploads go to `/sdcard/Download`
or, for images and videos, `/sdcard/DCIM/Camera`. Local ADB uploads also scan
images and videos. The CLI checks upload support before asking for a missing
path or source. Pass `--yes` to approve `rm` without a prompt; scripts must pass it
explicitly.

```sh
mobilerun device file list /sdcard emulator-5554
```

| Files | Purpose |
| --- | --- |
| `list.py` | List device files as a table or JSON |
| `push.py`, `pull.py` | Transfer files to or from a device |
| `rm.py` | Confirm and delete a device file |

See [device commands](../README.md) for shared target options.
