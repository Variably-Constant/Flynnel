#!/usr/bin/env python3
"""
Flynnel TPU JAX bridge.

Spawned as a child process by `flynnel::backend::tpu_jax::TpuJaxBackend`.
Reads line-oriented JSON requests from stdin, writes line-oriented JSON
responses to stdout. One request -> one response, in order.

Wire protocol (every message is a single JSON object on one line; the
bytes of a call's arrays follow its line and its response's line):

  Request                                                | Response
  -------------------------------------------------------+-----------------------------------
  {"op":"ping"}                                          | {"ok":true,"devices":[...], "jax_version":"..."}
  {"op":"register","name":"foo","source":"def foo(c,*a):..."} | {"ok":true,"handle":<u64>}
  {"op":"dispatch","handle":<u64>,"count":<u32>,"args":[...]} | {"ok":true}
  {"op":"call","handle":<u64>,"count":<u32>,"arrays":[...],"bytes":<int>} | {"ok":true,"arrays":[...],"bytes":<int>}
  {"op":"shutdown"}                                      | {"ok":true,"goodbye":true}
  (any unknown op)                                       | {"ok":false,"error":"..."}

KernelArg encoding (the "args" array elements):

  {"i32":<int>}  {"i64":<int>}  {"u32":<int>}  {"u64":<int>}
  {"f32":<float>}  {"f64":<float>}  {"device_ptr":<int>}

Array description (the "arrays" elements, in the order their bytes
follow the line, `bytes` in all; each array's numbers are row by row
and little-endian):

  {"dtype":"float32","shape":[<int>,...],"bytes":<int>}

`register` exec()s the supplied source into a private namespace, looks
up the function bound to `name`, jax.jit()s it, and stores it by handle.
`dispatch` looks the function up by handle, unpacks args into positional
parameters (count first, then the arg values in caller-supplied order),
calls the function, and blocks until the result device-array
materializes (so the caller can rely on the launch having completed
when the response arrives).
`call` does the same with arrays as the arguments and responds with the
arrays the function returned: one for an array or a number, one for
each item of a tuple or a list, none for None.
"""

import json
import sys
import traceback

_REQUESTS = sys.stdin.buffer
_RESPONSES = sys.stdout.buffer


def _send(obj, arrays=()):
    """One response, and the bytes of its arrays, in a single write.

    What a kernel printed goes out first. The backend tells the two apart
    by a response's first key, which is always "ok", and a print from
    another thread cannot get between a response and its arrays.
    """
    sys.stdout.flush()
    _RESPONSES.write(b"".join([json.dumps(obj).encode(), b"\n", *arrays]))
    _RESPONSES.flush()


def _try_import_jax():
    try:
        import jax
        import jax.numpy as jnp
        return jax, jnp, None
    except Exception as e:
        return None, None, str(e)


def _unpack_arg(arg):
    """Convert a single wire-protocol arg object to its Python value."""
    if not isinstance(arg, dict) or len(arg) != 1:
        raise ValueError(f"arg must be a single-key object, got {arg!r}")
    key, value = next(iter(arg.items()))
    if key in ("i32", "i64", "u32", "u64", "device_ptr"):
        return int(value)
    if key in ("f32", "f64"):
        return float(value)
    raise ValueError(f"unknown arg type {key!r}")


def _to_jax(jnp, descriptions, data):
    """The arrays described, cut from `data`, as JAX arrays."""
    import numpy as np

    arrays = []
    start = 0
    for described in descriptions:
        end = start + described["bytes"]
        array = np.frombuffer(data[start:end], np.dtype(described["dtype"]))
        array = array.reshape(described["shape"])
        start = end
        converted = jnp.asarray(array)
        if converted.dtype == array.dtype:
            arrays.append(converted)
        elif array.ndim == 0:
            # JAX has no 64-bit numbers here. It gives a number of Python the
            # type of the array that the kernel combines it with.
            arrays.append(array.item())
        else:
            raise ValueError(
                f"JAX turns {array.dtype} into {converted.dtype} by default. "
                f"Pass an array of {converted.dtype} numbers, or keep "
                f'{array.dtype} with jax.config.update("jax_enable_x64", True) '
                "at the start of the kernel's source"
            )
    return arrays


def _from_jax(result):
    """What a kernel returned, as descriptions and the bytes of each array."""
    import numpy as np

    if result is None:
        result = ()
    if not isinstance(result, (tuple, list)):
        result = (result,)
    arrays = [np.asarray(item) for item in result]
    if any(array.dtype == object for array in arrays):
        raise ValueError(
            "a kernel returns an array, a number, or a tuple or list of these"
        )
    data = [array.tobytes() for array in arrays]
    described = [
        {"dtype": array.dtype.name, "shape": array.shape, "bytes": len(part)}
        for array, part in zip(arrays, data)
    ]
    return described, data


def main():
    jax, jnp, import_err = _try_import_jax()
    next_handle = 1
    kernels = {}  # handle -> (jit_function, original_callable)

    for line in _REQUESTS:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")

            if op == "ping":
                if jax is None:
                    _send({"ok": False, "error": f"jax import failed: {import_err}"})
                    continue
                try:
                    devices = [str(d) for d in jax.devices()]
                except Exception as e:
                    devices = []
                    err = f"jax.devices() failed: {e}"
                    _send({"ok": False, "error": err, "jax_version": jax.__version__})
                    continue
                _send({
                    "ok": True,
                    "devices": devices,
                    "jax_version": getattr(jax, "__version__", "unknown"),
                })

            elif op == "register":
                if jax is None:
                    _send({"ok": False, "error": f"jax not importable: {import_err}"})
                    continue
                name = req.get("name")
                source = req.get("source")
                if not isinstance(name, str) or not isinstance(source, str):
                    _send({"ok": False, "error": "register requires 'name' and 'source' strings"})
                    continue
                ns = {"jax": jax, "jnp": jnp}
                exec(source, ns)
                if name not in ns or not callable(ns[name]):
                    _send({"ok": False, "error": f"source must define a callable named {name!r}"})
                    continue
                original = ns[name]
                # count (first positional arg) is the dispatch dimension /
                # output-shape parameter by contract (see module docstring,
                # `def foo(c, *a)`). Mark it static so JAX can use it as a
                # concrete Python int at trace time - kernels routinely use
                # count to size jnp.arange / jnp.zeros / etc, which require
                # a concrete shape. Without static_argnums the kernel sees
                # an abstract tracer and any `int(count)` or shape-using
                # call raises ConcretizationTypeError at jit-compile time.
                # The trade-off: each distinct count value triggers a fresh
                # jit compilation. That matches consumer expectations - a
                # different count is a different output shape.
                jit_fn = jax.jit(original, static_argnums=(0,))
                handle = next_handle
                next_handle += 1
                kernels[handle] = (jit_fn, original)
                _send({"ok": True, "handle": handle})

            elif op == "dispatch":
                if jax is None:
                    _send({"ok": False, "error": f"jax not importable: {import_err}"})
                    continue
                handle = req.get("handle")
                count = req.get("count")
                args = req.get("args", [])
                if handle not in kernels:
                    _send({"ok": False, "error": f"unknown handle {handle}"})
                    continue
                try:
                    py_args = [_unpack_arg(a) for a in args]
                except ValueError as e:
                    _send({"ok": False, "error": str(e)})
                    continue
                jit_fn, _original = kernels[handle]
                try:
                    result = jit_fn(int(count), *py_args)
                    # Block until materialized so the caller can rely on
                    # launch completion when this response arrives.
                    if hasattr(result, "block_until_ready"):
                        result.block_until_ready()
                except Exception as e:
                    _send({"ok": False, "error": f"jit call failed: {e}"})
                    continue
                _send({"ok": True})

            elif op == "call":
                # Read before anything can fail, so that a refused call
                # leaves no bytes in the pipe for the next request.
                data = _REQUESTS.read(req["bytes"])
                if jax is None:
                    _send({"ok": False, "error": f"jax not importable: {import_err}"})
                    continue
                handle = req["handle"]
                if handle not in kernels:
                    _send({"ok": False, "error": f"unknown handle {handle}"})
                    continue
                jit_fn, _original = kernels[handle]
                try:
                    arrays = _to_jax(jnp, req["arrays"], data)
                    described, out = _from_jax(jit_fn(req["count"], *arrays))
                except Exception as e:
                    _send({"ok": False, "error": f"{type(e).__name__}: {e}"})
                    continue
                total = sum(len(part) for part in out)
                _send({"ok": True, "arrays": described, "bytes": total}, out)

            elif op == "shutdown":
                _send({"ok": True, "goodbye": True})
                return

            else:
                _send({"ok": False, "error": f"unknown op {op!r}"})

        except json.JSONDecodeError as e:
            _send({"ok": False, "error": f"json decode: {e}"})
        except Exception:
            _send({"ok": False, "error": traceback.format_exc()})


if __name__ == "__main__":
    main()
