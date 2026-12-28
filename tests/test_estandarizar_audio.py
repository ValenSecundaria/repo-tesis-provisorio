"""Pruebas unitarias para el estandarizador / preprocesador de audio para Whisper."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.estandarizar_audio import (
    estandarizar_audio,
    estandarizar_lote,
    verificar_ffmpeg,
)

CLAVES_RESUMEN_ESPERADAS = {
    "formato",
    "frecuencia_muestreo_hz",
    "canales",
    "duracion_s",
    "tamano_kb",
}


def calcular_sha256(ruta_archivo: Path) -> str:
    """Calcula el hash SHA-256 de un archivo."""
    hasher = hashlib.sha256()
    with ruta_archivo.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(65536), b""):
            hasher.update(bloque)
    return hasher.hexdigest()


def crear_wav_estereo_sintetico(
    ruta_destino: Path,
    frecuencia_muestreo: int = 44100,
    duracion_s: float = 0.5,
) -> Path:
    """Genera un archivo WAV estéreo sintético en la ruta indicada."""
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    cantidad_muestras = int(frecuencia_muestreo * duracion_s)
    tiempo = np.linspace(0.0, duracion_s, cantidad_muestras, endpoint=False)
    canal_izquierdo = 0.3 * np.sin(2.0 * np.pi * 440.0 * tiempo)
    canal_derecho = 0.3 * np.sin(2.0 * np.pi * 880.0 * tiempo)
    senal_estereo = np.column_stack((canal_izquierdo, canal_derecho)).astype(np.float32)
    sf.write(str(ruta_destino), senal_estereo, frecuencia_muestreo, subtype="PCM_16")
    return ruta_destino


def convertir_con_ffmpeg(ruta_origen: Path, ruta_destino: Path) -> Path:
    """Convierte un audio sintético a otro formato (ej. .ogg o .flac) usando ffmpeg."""
    ruta_ffmpeg = verificar_ffmpeg()
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    resultado = subprocess.run(
        [ruta_ffmpeg, "-y", "-i", str(ruta_origen), str(ruta_destino)],
        capture_output=True,
        text=True,
        check=False,
    )
    if resultado.returncode != 0:
        raise RuntimeError(
            f"No se pudo generar el archivo de prueba '{ruta_destino}': {resultado.stderr}"
        )
    return ruta_destino


class PruebasEstandarizadorAudio(unittest.TestCase):
    """Suite de pruebas para el estandarizador / preprocesador de audio."""

    def test_verificar_ffmpeg_devuelve_ruta_existente(self) -> None:
        """verificar_ffmpeg() debe devolver una ruta existente al ejecutable."""
        ruta_ffmpeg = verificar_ffmpeg()
        self.assertIsInstance(ruta_ffmpeg, str)
        self.assertTrue(len(ruta_ffmpeg) > 0)
        self.assertTrue(Path(ruta_ffmpeg).is_file())

    def test_estandarizar_audio_wav_estereo_44100_y_formatos_comprimidos(self) -> None:
        """estandarizar_audio() convierte WAV 44.1 kHz estéreo, OGG y FLAC a WAV 16 kHz mono PCM_16."""
        with tempfile.TemporaryDirectory() as carpeta_temp:
            base = Path(carpeta_temp)
            wav_origen = crear_wav_estereo_sintetico(base / "entrada" / "muestra_estereo.wav")
            ogg_origen = convertir_con_ffmpeg(wav_origen, base / "entrada" / "muestra.ogg")
            flac_origen = convertir_con_ffmpeg(wav_origen, base / "entrada" / "muestra.flac")

            for archivo_origen in (wav_origen, ogg_origen, flac_origen):
                with self.subTest(archivo=archivo_origen.name):
                    ruta_salida = base / "salida" / f"{archivo_origen.stem}_estandarizado.wav"
                    resumen = estandarizar_audio(str(archivo_origen), str(ruta_salida))

                    self.assertTrue(ruta_salida.is_file())

                    info = sf.info(str(ruta_salida))
                    self.assertEqual(info.samplerate, 16000)
                    self.assertEqual(info.channels, 1)
                    self.assertEqual(info.subtype, "PCM_16")

                    self.assertIn("antes", resumen)
                    self.assertIn("despues", resumen)
                    self.assertTrue(CLAVES_RESUMEN_ESPERADAS.issubset(resumen["antes"].keys()))
                    self.assertTrue(CLAVES_RESUMEN_ESPERADAS.issubset(resumen["despues"].keys()))
                    self.assertEqual(resumen["despues"]["frecuencia_muestreo_hz"], 16000)
                    self.assertEqual(resumen["despues"]["canales"], "mono")

    def test_archivo_original_intacto_y_proteccion_data_raw(self) -> None:
        """El archivo original conserva su SHA-256 y guardar en data/raw/ lanza ValueError."""
        with tempfile.TemporaryDirectory() as carpeta_temp:
            base = Path(carpeta_temp)
            wav_origen = crear_wav_estereo_sintetico(base / "original.wav")
            hash_antes = calcular_sha256(wav_origen)

            ruta_salida = base / "procesado" / "original.wav"
            estandarizar_audio(str(wav_origen), str(ruta_salida))

            hash_despues = calcular_sha256(wav_origen)
            self.assertEqual(hash_antes, hash_despues)

            ruta_prohibida = Path("data") / "raw" / "no_debe_crearse.wav"
            with self.assertRaises(ValueError):
                estandarizar_audio(str(wav_origen), str(ruta_prohibida))
            self.assertFalse(ruta_prohibida.exists())

    def test_estandarizar_lote_recursivo(self) -> None:
        """estandarizar_lote() recorre subcarpetas, convierte audios soportados y devuelve resúmenes."""
        with tempfile.TemporaryDirectory() as carpeta_temp:
            base = Path(carpeta_temp)
            carpeta_entrada = base / "lote_entrada"
            carpeta_salida = base / "lote_salida"

            wav_raiz = crear_wav_estereo_sintetico(carpeta_entrada / "hablante_a.wav")
            wav_sub = crear_wav_estereo_sintetico(
                carpeta_entrada / "train" / "subgrupo" / "hablante_b.wav"
            )
            convertir_con_ffmpeg(wav_raiz, carpeta_entrada / "val" / "hablante_c.flac")
            (carpeta_entrada / "notas.txt").write_text("archivo no soportado", encoding="utf-8")

            resultados = estandarizar_lote(str(carpeta_entrada), str(carpeta_salida))

            self.assertEqual(len(resultados), 3)

            salidas_esperadas = [
                carpeta_salida / "hablante_a.wav",
                carpeta_salida / "train" / "subgrupo" / "hablante_b.wav",
                carpeta_salida / "val" / "hablante_c.wav",
            ]
            for ruta_esperada in salidas_esperadas:
                self.assertTrue(ruta_esperada.is_file())
                info = sf.info(str(ruta_esperada))
                self.assertEqual(info.samplerate, 16000)
                self.assertEqual(info.channels, 1)
                self.assertEqual(info.subtype, "PCM_16")

            for resumen in resultados:
                self.assertIn("antes", resumen)
                self.assertIn("despues", resumen)
                self.assertTrue(CLAVES_RESUMEN_ESPERADAS.issubset(resumen["despues"].keys()))

            self.assertTrue(wav_sub.is_file())

    def test_compatibilidad_path_str_y_creacion_automatica_carpetas(self) -> None:
        """Acepta rutas Path y str, creando automáticamente carpetas destino anidadas."""
        with tempfile.TemporaryDirectory() as carpeta_temp:
            base = Path(carpeta_temp)
            wav_origen = crear_wav_estereo_sintetico(base / "origen" / "audio.wav")

            salida_con_path = base / "colab_simulado" / "nivel1" / "nivel2" / "por_path.wav"
            resumen_path = estandarizar_audio(wav_origen, salida_con_path)
            self.assertTrue(salida_con_path.is_file())
            self.assertEqual(resumen_path["despues"]["frecuencia_muestreo_hz"], 16000)

            salida_con_str = str(base / "local_simulado" / "a" / "b" / "por_str.wav")
            resumen_str = estandarizar_audio(str(wav_origen), salida_con_str)
            self.assertTrue(Path(salida_con_str).is_file())
            self.assertEqual(resumen_str["despues"]["canales"], "mono")

            lote_destino_path = base / "lote_anidado" / "x" / "y"
            resultados_lote = estandarizar_lote(base / "origen", lote_destino_path)
            self.assertEqual(len(resultados_lote), 1)
            self.assertTrue((lote_destino_path / "audio.wav").is_file())


if __name__ == "__main__":
    unittest.main()
