# Instrucciones para agentes — Scene Orchestrator

Complementa `~/AGENTS.md`. Este proyecto cambia asignaciones de VRAM y puede cortar llamadas activas.

## Reglas

1. Antes de cambiar código o escenas, ejecutar `python3 orchestrator.py status` y consultar GBrain.
2. No ejecutar una transición real para probar código. Usar `--dry-run`; una transición real solo ante petición explícita o triggers `promod`/`permod`.
3. Nunca iniciar, detener o lanzar `llama-server` directamente. Usar exclusivamente la API de llama-monitor a través de este orquestador.
4. Personal es una invariante bajo demanda: LLM GPU0; ASR/TTS GPU1; `voice-stack.target` y `voice-watchdog.timer` activos solo tras `permod`/`personal`. Nunca habilitarlos al boot.
5. Technical es una invariante: LLM GPU0+GPU1; `voice-stack.target`, watchdog y todos los units de voz (incluido `voice-local-tls`) inactivos.
6. No volver a unidades individuales obsoletas en las escenas. La pila de voz se controla exclusivamente por `voice-stack.target`.
7. Ante un fallo, un rollback como máximo. Nunca agregar reintentos automáticos infinitos.
8. Tras modificar el orquestador: `py_compile`, `status`, los dos `--dry-run` y confirmar que la escena activa conserva `production/stable`.
9. No leer, imprimir ni versionar secretos de `~/.env`, Cloudflare o LiveKit.

## Trigger contract

- `promod` / modo técnico → `python3 ~/ai-agents/scene-orchestrator/orchestrator.py technical`
- `permod` / modo personal → `python3 ~/ai-agents/scene-orchestrator/orchestrator.py personal`
- `toggle` → solo si `status` identifica una escena exacta; si no, seleccionar explícitamente.
