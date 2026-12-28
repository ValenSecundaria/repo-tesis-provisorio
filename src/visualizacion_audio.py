"""Utilidades para carga, análisis básico y visualización de señales de audio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.figure import Figure


def _convertir_a_mono(senal: np.ndarray) -> np.ndarray:
    """Convierte una señal 1D o multicanal a un arreglo 1D mono."""
    arreglo = np.asarray(senal, dtype=np.float32)
    if arreglo.ndim == 1:
        return arreglo
    if arreglo.ndim == 2:
        if arreglo.shape[0] <= arreglo.shape[1]:
            return librosa.to_mono(arreglo)
        return np.mean(arreglo, axis=1, dtype=np.float32)
    raise ValueError(f"Se esperaba una señal 1D o 2D, pero se recibió forma {arreglo.shape}.")


def cargar_audio(ruta_audio: str) -> tuple[np.ndarray, int]:
    """Carga un archivo de audio preservando su frecuencia de muestreo y canales originales.

    Args:
        ruta_audio: Ruta al archivo de audio.

    Returns:
        Tupla ``(senal, frecuencia_muestreo)`` con la señal como ``np.ndarray``
        y la frecuencia de muestreo en Hz como entero.

    Raises:
        FileNotFoundError: Si el archivo no existe en la ruta indicada.
    """
    ruta = Path(ruta_audio)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de audio: {ruta}")

    senal, frecuencia_muestreo = librosa.load(str(ruta), sr=None, mono=False)
    return senal, int(frecuencia_muestreo)


def detectar_segmentos_voz(
    senal: np.ndarray,
    frecuencia_muestreo: int,
    umbral_db: float = 30.0,
) -> list[tuple[float, float]]:
    """Identifica intervalos de voz frente a silencio mediante energía en decibelios.

    Args:
        senal: Señal de audio 1D (mono) o 2D (multicanal).
        frecuencia_muestreo: Frecuencia de muestreo de la señal en Hz.
        umbral_db: Umbral en dB por debajo del pico para considerar silencio.

    Returns:
        Lista de tuplas ``(inicio_s, fin_s)`` en segundos para cada segmento con voz.
    """
    if frecuencia_muestreo <= 0:
        raise ValueError("La frecuencia de muestreo debe ser un entero positivo.")

    senal_mono = _convertir_a_mono(senal)
    if senal_mono.size == 0:
        return []

    intervalos = librosa.effects.split(senal_mono, top_db=umbral_db)
    return [
        (round(float(inicio) / frecuencia_muestreo, 4), round(float(fin) / frecuencia_muestreo, 4))
        for inicio, fin in intervalos
    ]


def obtener_resumen_audio(ruta_audio: str) -> dict[str, Any]:
    """Calcula un resumen técnico y acústico básico de un archivo de audio.

    Args:
        ruta_audio: Ruta al archivo de audio.

    Returns:
        Diccionario con formato, duración, frecuencia de muestreo, canales,
        amplitud pico, energía RMS y porcentaje estimado de silencio.
    """
    ruta = Path(ruta_audio)
    senal, frecuencia_muestreo = cargar_audio(str(ruta))
    senal_mono = _convertir_a_mono(senal)

    try:
        info = sf.info(str(ruta))
        formato = info.format
    except Exception:
        formato = ruta.suffix.lstrip(".").upper() or "DESCONOCIDO"

    num_muestras = int(senal_mono.shape[0])
    duracion_s = float(num_muestras) / float(frecuencia_muestreo) if frecuencia_muestreo > 0 else 0.0

    if senal.ndim == 1:
        canales = "mono"
    else:
        num_canales = int(min(senal.shape[0], senal.shape[1]))
        if num_canales == 1:
            canales = "mono"
        elif num_canales == 2:
            canales = "estéreo"
        else:
            canales = f"{num_canales} canales"

    amplitud_pico = float(np.max(np.abs(senal))) if senal.size > 0 else 0.0
    energia_rms = float(np.sqrt(np.mean(np.square(senal_mono, dtype=np.float64)))) if senal_mono.size > 0 else 0.0

    segmentos_voz = detectar_segmentos_voz(senal_mono, frecuencia_muestreo)
    duracion_voz_s = sum(fin - inicio for inicio, fin in segmentos_voz)
    if duracion_s > 0:
        porcentaje_silencio = max(0.0, min(100.0, (1.0 - duracion_voz_s / duracion_s) * 100.0))
    else:
        porcentaje_silencio = 100.0

    return {
        "formato": formato,
        "duracion_s": round(duracion_s, 4),
        "frecuencia_muestreo_hz": frecuencia_muestreo,
        "canales": canales,
        "amplitud_pico": round(amplitud_pico, 6),
        "energia_rms": round(energia_rms, 6),
        "porcentaje_silencio": round(porcentaje_silencio, 2),
    }


def graficar_audio(
    ruta_audio: str,
    umbral_db: float = 30.0,
    ruta_guardado: str | None = None,
) -> Figure:
    """Genera una figura de dos paneles con forma de onda y espectrograma Log-Mel.

    El panel superior muestra la forma de onda en el tiempo resaltando las zonas
    con voz detectada frente a los silencios, además de marcar los picos máximo
    y mínimo. El panel inferior muestra el espectrograma Log-Mel de 80 bandas
    (compatible con Whisper) con barra de color en dB.

    Args:
        ruta_audio: Ruta al archivo de audio.
        umbral_db: Umbral en dB para la detección de segmentos de voz.
        ruta_guardado: Ruta opcional donde guardar la imagen generada.

    Returns:
        Instancia ``matplotlib.figure.Figure`` generada.
    """
    ruta = Path(ruta_audio)
    senal, frecuencia_muestreo = cargar_audio(str(ruta))
    senal_mono = _convertir_a_mono(senal)
    segmentos_voz = detectar_segmentos_voz(senal_mono, frecuencia_muestreo, umbral_db=umbral_db)

    tiempos = np.arange(senal_mono.size, dtype=np.float32) / float(frecuencia_muestreo)

    fig, (ax_onda, ax_mel) = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        gridspec_kw={"height_ratios": [1.0, 1.2]},
        constrained_layout=True,
    )

    # Panel 1: Forma de onda con zonas de voz/silencio y picos máximo/mínimo
    ax_onda.set_facecolor("#f4f4f6")
    for indice, (inicio_s, fin_s) in enumerate(segmentos_voz):
        etiqueta = "Voz detectada" if indice == 0 else None
        ax_onda.axvspan(inicio_s, fin_s, color="#cfe8ff", alpha=0.75, label=etiqueta)

    ax_onda.plot(tiempos, senal_mono, color="#1f4e79", linewidth=0.8, label="Forma de onda")

    if senal_mono.size > 0:
        idx_max = int(np.argmax(senal_mono))
        idx_min = int(np.argmin(senal_mono))
        ax_onda.scatter(
            [tiempos[idx_max]],
            [senal_mono[idx_max]],
            color="#d62728",
            s=45,
            zorder=5,
            label=f"Pico máximo ({senal_mono[idx_max]:.3f})",
        )
        ax_onda.scatter(
            [tiempos[idx_min]],
            [senal_mono[idx_min]],
            color="#ff7f0e",
            s=45,
            zorder=5,
            label=f"Pico mínimo ({senal_mono[idx_min]:.3f})",
        )

    ax_onda.set_title(f"Forma de onda y detección de voz — {ruta.name} (umbral={umbral_db} dB)")
    ax_onda.set_xlabel("Tiempo (s)")
    ax_onda.set_ylabel("Amplitud")
    ax_onda.set_xlim(0.0, float(tiempos[-1]) if tiempos.size > 0 else 1.0)
    ax_onda.grid(True, linestyle="--", alpha=0.35)
    ax_onda.legend(loc="upper right", fontsize="small", framealpha=0.9)

    # Panel 2: Espectrograma Log-Mel (80 bandas como Whisper)
    espectrograma_mel = librosa.feature.melspectrogram(
        y=senal_mono,
        sr=frecuencia_muestreo,
        n_mels=80,
    )
    espectrograma_db = librosa.power_to_db(espectrograma_mel, ref=np.max)

    malla = librosa.display.specshow(
        espectrograma_db,
        sr=frecuencia_muestreo,
        x_axis="time",
        y_axis="mel",
        ax=ax_mel,
        cmap="magma",
    )
    ax_mel.set_title("Espectrograma Log-Mel (80 bandas)")
    ax_mel.set_xlabel("Tiempo (s)")
    ax_mel.set_ylabel("Frecuencia (Hz)")
    barra_color = fig.colorbar(malla, ax=ax_mel, format="%+2.0f dB")
    barra_color.set_label("Potencia (dB)")

    if ruta_guardado is not None:
        destino = Path(ruta_guardado)
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(destino), dpi=150, bbox_inches="tight")

    return fig
