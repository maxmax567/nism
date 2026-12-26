# `.nixprt` v0.1 implementado

La implementación inicial usa un contenedor little-endian con cuatro zonas:

```text
header de 56 bytes
manifest UTF-8
índice fijo de variantes
blobs de datos
```

El magic es `NIXP`. Cada variante tiene nombre, `Precision`, offset, longitud y checksum FNV-1a 64-bit. El checksum sirve para detectar corrupción accidental; no es una firma criptográfica.

La API actual es:

```cpp
nism::nixprt::write(path, package);
auto package = nism::nixprt::read(path);
```

Esta base permite probar el ciclo de escritura, lectura y validación sin depender todavía de un parser CBOR, CUDA o bibliotecas externas. En una versión posterior se añadirá el manifest determinista completo, alineación de blobs, firma opcional y compatibilidad con variantes empaquetadas reales.
