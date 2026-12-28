"""Estandarizador / preprocesador de audio para Whisper (WAV PCM 16-bit, 16 kHz, mono)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.visualizacion_audio import obtener_resumen_audio

EXTENSIONES_SOPORTADAS: set[str] = {
    ".mp3",
    ".wav",
    ".ogg",
    ".m4a",
    ".flac",
    ".aac",
    ".opus",
    ".wma",
    ".webm",
}


def verificar_ffmpeg() -> str:
    """Verifica que ``ffmpeg`` esté disponible en el entorno del sistema.

    Returns:
        Ruta absoluta al ejecutable ``ffmpeg`` encontrado en el ``PATH``.

    Raises:
        RuntimeError: Si ``ffmpeg`` no está instalado o no se encuentra en ``PATH``.
    """
    ruta_ffmpeg = shutil.which("ffmpeg")
    if ruta_ffmpeg is None:
        raise RuntimeError(
            "No se encontró 'ffmpeg' en el entorno del sistema. "
            "Instalalo según tu plataforma y volvé a intentar:\n"
            "  - Windows: winget install Gyan.FFmpeg  (o choco install ffmpeg)\n"
            "  - Linux / Google Colab: sudo apt-get update && sudo apt-get install -y ffmpeg\n"
            "  - macOS: brew install ffmpeg"
        )
    return ruta_ffmpeg


def _esta_en_data_raw(ruta: Path) -> bool:
    """Indica si una ruta apunta al directorio ``data/raw/`` o a su interior."""
    ruta_resuelta = ruta.resolve()
    carpeta_raw_local = Path("data/raw").resolve()
    try:
        ruta_resuelta.relative_to(carpeta_raw_local)
        return True
    except ValueError:
        pass

    partes = [parte.lower() for parte in ruta_resuelta.parts]
    for indice in range(len(partes) - 1):
        if partes[indice] == "data" and partes[indice + 1] == "raw":
            return True
    return False


def _construir_ruta_salida_por_defecto(entrada: Path) -> Path:
    """Genera la ruta de salida por defecto bajo ``data/processed/`` con extensión ``.wav``."""
    entrada_resuelta = entrada.resolve()
    carpeta_raw_local = Path("data/raw").resolve()
    try:
        relativa = entrada_resuelta.relative_to(carpeta_raw_local)
        return Path("data/processed") / relativa.with_suffix(".wav")
    except ValueError:
        pass

    partes_minusculas = [parte.lower() for parte in entrada_resuelta.parts]
    for indice in range(len(partes_minusculas) - 1):
        if partes_minusculas[indice] == "data" and partes_minusculas[indice + 1] == "raw":
            raiz_proyecto = Path(*entrada_resuelta.parts[:indice])
            relativa = Path(*entrada_resuelta.parts[indice + 2 :])
            return raiz_proyecto / "data" / "processed" / relativa.with_suffix(".wav")

    return Path("data/processed") / f"{entrada.stem}.wav"


def _construir_resumen_comparativo(ruta_audio: Path) -> dict[str, Any]:
    """Obtiene los campos técnicos clave y el tamaño en KB de un archivo de audio."""
    resumen = obtener_resumen_audio(str(ruta_audio))
    tamano_kb = round(ruta_audio.stat().st_size / 1024, 2)
    return {
        "formato": resumen["formato"],
        "frecuencia_muestreo_hz": resumen["frecuencia_muestreo_hz"],
        "canales": resumen["canales"],
        "duracion_s": resumen["duracion_s"],
        "tamano_kb": tamano_kb,
    }


def estandarizar_audio(
    ruta_entrada: str,
    ruta_salida: str | None = None,
    frecuencia_objetivo: int = 16000,
    canal_mono: bool = True,
) -> dict[str, Any]:
    """Estandariza un archivo de audio a formato WAV PCM 16-bit listo para Whisper.

    Convierte el audio de entrada mediante ``ffmpeg`` sin modificar el archivo
    original y devuelve un resumen comparativo técnico de antes y después del
    preprocesamiento.

    Args:
        ruta_entrada: Ruta al archivo de audio original.
        ruta_salida: Ruta destino del archivo ``.wav`` estandarizado. Si es ``None``,
            se genera automáticamente bajo ``data/processed/`` preservando la
            subcarpeta relativa cuando el origen está dentro de ``data/raw/``.
        frecuencia_objetivo: Frecuencia de muestreo objetivo en Hz (por defecto 16000).
        canal_mono: Si es ``True``, convierte la señal a un único canal mono.

    Returns:
        Diccionario con las claves ``ruta_entrada``, ``ruta_salida``, ``antes`` y
        ``despues``, incluyendo formato, frecuencia de muestreo, canales, duración
        en segundos y tamaño en KB.

    Raises:
        FileNotFoundError: Si ``ruta_entrada`` no existe.
        ValueError: Si ``frecuencia_objetivo`` no es positiva, o si ``ruta_salida``
            coincide con ``ruta_entrada`` o apunta dentro de ``data/raw/``.
        RuntimeError: Si ``ffmpeg`` no está disponible o falla durante la conversión.
    """
    entrada = Path(ruta_entrada)
    if not entrada.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de audio de entrada: {entrada}")

    if frecuencia_objetivo <= 0:
        raise ValueError("La frecuencia objetivo debe ser un entero positivo.")

    ruta_ffmpeg = verificar_ffmpeg()

    salida = (
        _construir_ruta_salida_por_defecto(entrada)
        if ruta_salida is None
        else Path(ruta_salida)
    )

    if salida.resolve() == entrada.resolve():
        raise ValueError(
            "La ruta de salida no puede coincidir con la ruta de entrada para evitar "
            "sobrescribir el archivo original."
        )

    if _esta_en_data_raw(salida):
        raise ValueError(
            f"La ruta de salida no puede apuntar dentro de 'data/raw/': {salida}"
        )

    salida.parent.mkdir(parents=True, exist_ok=True)

    comando = [ruta_ffmpeg, "-y", "-i", str(entrada)]
    if canal_mono:
        comando.extend(["-ac", "1"])
    comando.extend(
        [
            "-ar",
            str(frecuencia_objetivo),
            "-c:a",
            "pcm_s16le",
            str(salida),
        ]
    )

    resultado = subprocess.run(
        comando,
        capture_output=True,
        text=True,
        check=False,
    )
    if resultado.returncode != 0:
        detalle_error = resultado.stderr.strip() or "Sin detalles en stderr."
        raise RuntimeError(
            f"Error al estandarizar el audio '{entrada}' con ffmpeg "
            f"(código {resultado.returncode}):\n{detalle_error}"
        )

    resumen_antes = _construir_resumen_comparativo(entrada)
    resumen_despues = _construir_resumen_comparativo(salida)

    return {
        "ruta_entrada": str(entrada),
        "ruta_salida": str(salida),
        "antes": resumen_antes,
        "despues": resumen_despues,
    }


def estandarizar_lote(
    carpeta_entrada: str,
    carpeta_salida: str,
    frecuencia_objetivo: int = 16000,
) -> list[dict[str, Any]]:
    """Estandariza recursivamente todos los audios soportados de una carpeta.

    Recorre ``carpeta_entrada`` en orden determinístico, convierte cada archivo
    cuya extensión pertenezca a ``EXTENSIONES_SOPORTADAS`` y replica la estructura
    de subcarpetas dentro de ``carpeta_salida`` con extensión ``.wav``.

    Args:
        carpeta_entrada: Ruta de la carpeta raíz con los audios originales.
        carpeta_salida: Ruta de la carpeta destino para los audios estandarizados.
        frecuencia_objetivo: Frecuencia de muestreo objetivo en Hz (por defecto 16000).

    Returns:
        Lista de diccionarios comparativos devueltos por ``estandarizar_audio`` para
        cada archivo procesado.

    Raises:
        FileNotFoundError: Si ``carpeta_entrada`` no existe.
        NotADirectoryError: Si ``carpeta_entrada`` existe pero no es un directorio.
    """
    origen = Path(carpeta_entrada)
    if not origen.exists():
        raise FileNotFoundError(f"No se encontró la carpeta de entrada: {origen}")
    if not origen.is_dir():
        raise NotADirectoryError(f"La ruta de entrada no es un directorio: {origen}")

    destino_base = Path(carpeta_salida)
    archivos_audio = sorted(
        archivo
        for archivo in origen.rglob("*")
        if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES_SOPORTADAS
    )

    resultados: list[dict[str, Any]] = []
    for archivo in archivos_audio:
        ruta_relativa = archivo.relative_to(origen)
        ruta_destino = destino_base / ruta_relativa.with_suffix(".wav")
        resumen = estandarizar_audio(
            ruta_entrada=str(archivo),
            ruta_salida=str(ruta_destino),
            frecuencia_objetivo=frecuencia_objetivo,
        )
        resultados.append(resumen)

    return resultados
