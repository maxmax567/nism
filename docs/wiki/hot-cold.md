# Política hot/cold de Expert Cells

## Resumen

La política hot/cold decide qué Expert Cells son candidatas a permanecer en GPU y cuáles deben ejecutarse en CPU o permanecer en RAM. Está pensada para modelos cuyo número total de parámetros supera la VRAM disponible, pero cuyo routing activa solo una fracción por token.

La unidad de decisión es el experto y el lote de tokens asignado, no cada token individual. Mover pesos por token destruiría el beneficio del routing.

## API actual

```cpp
nism::ExpertCellBank bank(512, std::move(experts));
bank.set_routing_mode(nism::RoutingMode::Top1);
bank.set_placement_mode(nism::PlacementMode::Automatic);
bank.set_gpu_expert_capacity(2);
bank.set_cpu_batch_threshold(32);
```

Modo manual:

```cpp
bank.set_placement_mode(nism::PlacementMode::Manual);
bank.set_expert_device(0, nism::ExpertDevice::CUDA);
bank.set_expert_device(1, nism::ExpertDevice::CUDA);
bank.set_expert_device(2, nism::ExpertDevice::CPU);
```

## Estadísticas

```cpp
const auto& policy = bank.placement_policy();
for (std::size_t i = 0; i < policy.usage().size(); ++i) {
    const auto& s = policy.usage()[i];
    std::cout << i << ": "
              << s.tokens << " tokens, "
              << s.cpu_dispatches << " CPU dispatches, "
              << s.cuda_dispatches << " CUDA dispatches\n";
}
```

Las estadísticas actuales son de planificación y dispatch. Mientras el dispatcher CUDA de Expert Cells no esté conectado, una decisión CUDA puede acabar en el backend CPU. Esto se documenta deliberadamente para no confundir una preferencia con una transferencia real de memoria.

## Política automática

La política automática mantiene un contador acumulado de tokens. Después de cada forward:

1. cuenta los tokens del lote;
2. actualiza el histórico;
3. ordena expertos por uso acumulado;
4. selecciona los más utilizados hasta la capacidad GPU;
5. evita recomendar GPU si el lote es menor que el umbral CPU.

El sistema usa un ranking simple y determinista. En una fase posterior se añadirá un coste compuesto:

```text
score = frecuencia × beneficio_GPU
      - coste_transferencia
      - presión_VRAM
      - penalización_de_latencia
```

## Cómo elegir los valores

Para una RTX 3060:

- `gpu_expert_capacity = 1–2` si el backbone consume mucha VRAM.
- `gpu_expert_capacity = 2–3` si las Expert Cells son pequeñas.
- `cpu_batch_threshold = 16–64` como rango inicial.
- usar perfiles reales antes de fijar valores permanentes.

Si el experto matemático recibe 3 tokens por lote y es pequeño, CPU suele ser razonable. Si recibe 128 tokens y contiene varias capas grandes, cargarlo o mantenerlo en GPU puede compensar.

## Plan futuro de caché

La política prevista para CUDA tendrá una caché por bytes:

```text
resident_bytes + expert_bytes <= gpu_budget
```

Se usará una combinación de:

- frecuencia acumulada;
- recencia de uso;
- tamaño del experto;
- latencia medida;
- prioridad manual;
- predicción del router.

La descarga de un experto no debe destruir sus pesos ni el estado AdamW. En inferencia se descarga el peso residente; en entrenamiento también deben conservarse gradientes y momentos en RAM o almacenamiento persistente.

## Prefetch

El router produce una predicción antes de ejecutar la Expert Cell. Esa predicción permite iniciar una transferencia asíncrona mientras se termina la atención o la normalización anterior. El prefetch solo merece la pena si la probabilidad de reutilización supera el coste de transferir el experto.

## Agrupación por dispositivo

El dispatcher futuro debe crear grupos:

```text
GPU group: tokens de Expert Cell español
CPU group: tokens de Expert Cell matemáticas
GPU group: tokens de Expert Cell inglés
```

Después cada salida se reordena a la posición original. La operación lógica es equivalente a `gather_rows` y `scatter_rows`, pero con un executor por dispositivo.

## Limitaciones actuales

- La API de placement ya está integrada en `ExpertCellBank`.
- El backend CPU es funcional.
- El backend CUDA no mueve todavía automáticamente los pesos de las Expert Cells.
- La capacidad se expresa inicialmente en número de expertos, no en bytes.
- Las métricas de latencia y VRAM real se añadirán con el dispatcher CUDA.
- La ruta Soft sigue ejecutando todos los expertos y no se beneficia del ahorro Top-1.
