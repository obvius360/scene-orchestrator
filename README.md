# Obvius Scene Orchestrator

Orquesta las dos escenas mutuamente excluyentes del nodo GPU `obvius-lab`. Es la única vía para cambiar a la vez la visibilidad de GPU de llama-monitor, el preset LLM y la pila de voz.

## Escenas declarativas

| Escena | Trigger | LLM | GPUs LLM | Voz |
|---|---|---|---|---|
| `personal` | `permod`, `modo personal` | Gemma4 E4B Voice (`p1786802313582`) | GPU0 | inicia bajo demanda `voice-stack.target` + watchdog; ASR/TTS GPU1 |
| `technical` | `promod`, `modo técnico` | Qwen3.8 MTP-Vision (`p1786791561042`) | GPU0+GPU1 | detiene voz y watchdog completamente |

## Uso

```bash
cd ~/ai-agents/scene-orchestrator
python3 orchestrator.py status
python3 orchestrator.py personal
python3 orchestrator.py technical
python3 orchestrator.py toggle

# Nunca interrumpe servicios: enseña el plan exacto
python3 orchestrator.py personal --dry-run
python3 orchestrator.py technical --dry-run
```

`toggle` solo actúa si la escena actual valida exactamente. Si detecta un estado degradado o ambiguo, falla y exige seleccionar `personal` o `technical` de forma explícita.

## Orden de transición

1. Detiene `voice-stack.target` y comprueba que no queda ningún unit de voz activo.
2. Cambia `CUDA_VISIBLE_DEVICES` mediante la API oficial de llama-monitor.
3. Detiene y arranca llama-server mediante llama-monitor con el preset objetivo.
4. Verifica health, preset activo y GPUs físicas del proceso LLM.
5. En `personal`, inicia bajo demanda `voice-stack.target`, su watchdog y ejecuta el preflight de voz. Ninguno queda habilitado al boot; en `technical` ambos se detienen.
6. Si falla un paso, intenta **un único rollback** al preset, visibilidad GPU y estado de voz anterior. No entra en bucles de reintento.

## Invariantes

- Personal: LLM solo GPU0; ASR/TTS solo GPU1.
- Technical: el LLM usa GPU0+GPU1; ningún servicio de voz puede permanecer activo.
- No lanzar/matar `llama-server` directamente: solo llama-monitor en `:7778`.
- Las definiciones de escenas están en `scenes/*.toml`. No codificar IDs o topología fuera de ellas.

Consulta `AGENTS.md` antes de modificar el orquestador.
