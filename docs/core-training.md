# Core de entrenamiento de Nism

La primera etapa entrenable incluye `Tensor`, autograd dinámico, operaciones elementales, `matmul`, `ReLU`, MSE, `Linear` y `SGD`.

Ejemplo:

```cpp
nism::Linear model(1, 1);
nism::SGD optimizer(model.parameters(), 0.05f);

for (int step = 0; step < 300; ++step) {
    auto prediction = model.forward(x);
    auto loss = nism::mean_squared_error(prediction, y);
    loss.backward();
    optimizer.step();
    optimizer.zero_grad();
}
```

Este hito demuestra entrenamiento real sobre CPU sin dependencias externas. El siguiente bloque añadirá módulos, activaciones y serialización de checkpoints antes de construir el Transformer.
