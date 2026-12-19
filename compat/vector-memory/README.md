# vector-memory is now zerda-vector-memory

This package was renamed. The library is [zerda-vector-memory](https://pypi.org/project/zerda-vector-memory/), and
its code is at [github.com/zerdastudio/vector-memory](https://github.com/zerdastudio/vector-memory). The import name
is still `vector_memory`.

`pip install vector-memory` still works: this last release has no code of its own and installs
`zerda-vector-memory`. New projects should name `zerda-vector-memory` directly.

Coming from 2.0.1, remove the old package first:

```bash
pip uninstall vector-memory
pip install zerda-vector-memory
```

The 2.0.1 package and the new one own the same files, so removing 2.0.1 after the new one is installed deletes
them, and `import vector_memory` fails; pip does exactly that in an in-place `pip install -U vector-memory`. If it
happened to you:

```bash
pip install --force-reinstall --no-deps zerda-vector-memory
```

A fresh install is not affected.
