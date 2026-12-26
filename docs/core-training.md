# Core de entrenamiento de Nism

El core entrenable incluye `Tensor`, autograd dinámico, operaciones elementales, `matmul`, `ReLU`, MSE, `Module`, `Linear`, `SGD` y `AdamW`.

Ejemplo:

```cpp
nism::Linear model(1, 1);
nism::AdamW optimizer(model.parameters(), 0.05f);

for (int step = 0; step < 300; ++step) {
    auto prediction = model.forward(x);
    auto loss = nism::mean_squared_error(prediction, y);
    loss.backward();
    optimizer.step();
    optimizer.zero_grad();
}
```

`Module` expone parámetros nombrados mediante `named_parameters()`, mientras que `parameters()` conserva la API compacta para los optimizadores. `AdamW` mantiene momentos de primer y segundo orden, corrección de sesgo, weight decay desacoplado y contador de pasos.

Los checkpoints binarios usan la firma `NCKP`, incluyen versión, nombres y formas de parámetros, pesos y, opcionalmente, el estado completo de AdamW:

```cpp
nism::save_checkpoint("model.nckp", model, &optimizer);
nism::load_checkpoint("model.nckp", model, &optimizer);
```

## Módulos compuestos y Sequential

`Module` también define `forward(const Tensor&)`, lo que permite construir redes a partir de módulos hijos. `Sequential` aplica sus módulos en orden, registra automáticamente sus parámetros y genera nombres jerárquicos:

```cpp
nism::Sequential network;
network.add(std::make_shared<nism::Linear>(8, 32));
network.add(std::make_shared<nism::Linear>(32, 8));

auto output = network.forward(input);
for (const auto& parameter : network.named_parameters()) {
    // 0.weight, 0.bias, 1.weight, 1.bias
}
```

Los nombres jerárquicos se conservan en los checkpoints, por lo que una red compuesta puede guardarse y restaurarse con las mismas validaciones de forma y estructura.

Este hito demuestra entrenamiento real sobre CPU, composición de redes y reanudación del optimizador sin dependencias externas. El siguiente bloque añadirá activaciones y normalización antes de construir el Transformer.
