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

## Primer language model causal

Nism ya contiene las piezas del primer modelo de lenguaje pequeño entrenable en CPU:

- `Embedding` para convertir IDs de tokens en vectores.
- `RMSNorm` por secuencia.
- `CausalSelfAttention` con máscara triangular causal.
- `SwiGLU` para el feed-forward del bloque.
- `TransformerBlock` pre-norm con conexiones residuales.
- `LanguageModel` con cabeza de vocabulario.
- `softmax_rows` y `cross_entropy` con gradientes automáticos.
- `AdamW` y checkpoints compatibles con todos los parámetros anidados.

Ejemplo mínimo:

```cpp
nism::LanguageModel model(/*vocab=*/32000, /*embedding=*/256,
                         /*feedforward=*/1024, /*layers=*/4);
nism::AdamW optimizer(model.parameters(), 3e-4f);

auto logits = model.forward(token_ids); // [sequence, vocabulary]
auto loss = nism::cross_entropy(logits, next_token_ids);
loss.backward();
optimizer.step();
optimizer.zero_grad();
```

El test `language-model-test` entrena un modelo causal diminuto y verifica que hace overfitting sobre una secuencia pequeña. Esta implementación es deliberadamente CPU/f32 y sirve como referencia funcional; todavía faltan tokenizer, batching, posiciones aprendidas/rotatorias, KV cache, mixed precision y los kernels CUDA optimizados antes de escalar a modelos grandes.
