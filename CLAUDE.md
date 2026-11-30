# ai-engineering-roadmap

Diario de un curso personal de IA: lecciones (`docs/lessons/`), diario por sesión (`docs/journal/`), `docs/glossary.md` y scripts de ejercicios en `code/` (`fundamentals/`, `numpy/`; a partir de la sesión 035, PyTorch en `code/pytorch/`).

**El repo es PÚBLICO**: nada personal, rutas privadas ni claves en los commits. No está en producción.

## Entorno

- Servidor Ubuntu (`servidor-claude`), proyecto en `~/proyectos/ai-engineering-roadmap`. Sin GPU.
- Entorno virtual en `.venv/` (no va a git):
  ```bash
  source .venv/bin/activate
  ```
  Dentro del venv se usa `python`; fuera, `python3` (en Ubuntu no existe `python`).
- Recrear el venv si falta:
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
  ```
- **torch es solo CPU.** Nunca instalarlo sin el índice `whl/cpu`: bajaría la versión CUDA (varios GB de paquetes `nvidia-*`). `torch.cuda.is_available()` debe dar `False`; no usar `cuda` ni `mps` en el código.

## Cómo se prueba

No hay tests: cada script se ejecuta y se mira su salida.

```bash
source .venv/bin/activate
python -B code/numpy/034_vectorized_backpropagation.py
```

`.traspaso-ref/` (no va a git, no borrar) guarda la salida de referencia de cada script tal como salía en el Mac.

## Pendiente conocido

- `code/fundamentals/artificial_neuron.py` falla con `ValueError: Los vectores deben tener la misma dimensión` (ya fallaba en el Mac). Sin arreglar.

## Normas

- Las lecciones y el diario son historial: no reescribirlos.
- Conventional Commits, **sin atribución de IA**.
- No hacer push ni fusionar sin permiso del usuario; `main` está protegida por el hook `main-shield`.
