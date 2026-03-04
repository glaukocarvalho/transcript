# 🎤 Video Transcription Tool v2.0

Toolkit completo de transcrição de vídeo/áudio com **faster-whisper**, VAD, beam search, diarização, YouTube, resumo AI, e muito mais.

---

## Instalação

```bash
cd /Users/glauko/Desktop/projetos/transcript
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Diarização (opcional — instala PyTorch ~2.5GB):**
```bash
pip install pyannote.audio torch torchaudio
```

---

## 3 formas de usar

### 1. Interface Web (Streamlit)
```bash
./start.sh
```

### 2. CLI (Linha de Comando)
```bash
source venv/bin/activate
python cli.py video.mp4
```

### 3. API REST (FastAPI)
```bash
./start.sh api
# Docs: http://localhost:8000/docs
```

---

## Interface Web — 5 Páginas

| Página | Função |
|--------|--------|
| 🎤 Transcribe | Upload de vídeos/áudios, transcrição, edição, download |
| 🌍 YouTube | Colar URL, baixar e transcrever |
| 🔍 Search | Busca full-text com timestamps |
| 📚 History | Histórico de transcrições |
| 📊 Stats | Estatísticas do banco |

---

## CLI — Todos os Comandos

### Transcrição
```bash
python cli.py video.mp4
python cli.py video.mp4 --preset accurate
python cli.py audio.mp3 --model medium --language pt
python cli.py *.mp4 --formats txt srt json md pdf docx --output-dir ./out
```

### Presets
```bash
python cli.py video.mp4 --preset fast       # base, beam=1
python cli.py video.mp4 --preset balanced    # small, beam=5
python cli.py video.mp4 --preset accurate    # medium, beam=5
python cli.py video.mp4 --preset max         # large-v3, beam=10
```

### Tradução → inglês
```bash
python cli.py video.mp4 --translate --formats txt srt
```

### Hot words
```bash
python cli.py video.mp4 --hotwords "Python Django FastAPI"
```

### YouTube
```bash
python cli.py youtube "https://youtube.com/watch?v=..."
python cli.py youtube "URL" --preset accurate --formats srt
```

### Resumo AI + Capítulos (requer Ollama)
```bash
python cli.py video.mp4 --summary --chapters
```

### Identificação de falantes
```bash
python cli.py video.mp4 --diarize --hf-token TOKEN
```

### Legendas gravadas no vídeo
```bash
python cli.py video.mp4 --burn-subtitles
```

### Busca no histórico
```bash
python cli.py search "machine learning"
python cli.py search "termo" --timestamps
```

### Outros
```bash
python cli.py history              # ver histórico
python cli.py stats                # ver estatísticas
python cli.py realtime             # microfone em tempo real
python cli.py watch ./videos       # monitorar pasta
python cli.py api --port 8000      # iniciar API
```

---

## API REST

| Método | Endpoint | Descrição |
|--------|----------|-----------|
| POST | `/transcribe` | Enviar arquivo, receber transcrição |
| GET | `/transcriptions` | Listar histórico |
| GET | `/transcriptions/{id}` | Buscar por ID |
| DELETE | `/transcriptions/{id}` | Deletar |
| GET | `/search?q=texto` | Busca full-text |
| GET | `/stats` | Estatísticas |
| GET | `/models` | Modelos disponíveis |

```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@video.mp4" -F "model=small" -F "formats=json,srt"
```

---

## 9 Formatos de Exportação

| Formato | Ext | Uso |
|---------|-----|-----|
| TXT | `.txt` | Texto com timestamps |
| SRT | `.srt` | Legendas para players |
| VTT | `.vtt` | Legendas para web (HTML5) |
| ASS | `.ass` | Legendas estilizadas |
| JSON | `.json` | Dados estruturados |
| Markdown | `.md` | Documento formatado |
| CSV | `.csv` | Planilha com todos os dados |
| DOCX | `.docx` | Documento Word |
| PDF | `.pdf` | Relatório PDF |

---

## 16 Formatos de Mídia

**Vídeo:** `.mp4` `.mkv` `.avi` `.webm` `.mov` `.flv` `.wmv` `.m4v`
**Áudio:** `.mp3` `.wav` `.flac` `.aac` `.ogg` `.wma` `.m4a` `.opus`

---

## 20 Funcionalidades

| # | Feature | CLI | Web | API |
|---|---------|-----|-----|-----|
| 1 | Transcrição faster-whisper | ✅ | ✅ | ✅ |
| 2 | VAD + Beam search | ✅ | ✅ | ✅ |
| 3 | Presets de qualidade | ✅ | ✅ | ✅ |
| 4 | Hot words | ✅ | ✅ | ✅ |
| 5 | Tradução → inglês | ✅ | ✅ | ✅ |
| 6 | Confiança por segmento | ✅ | ✅ | ✅ |
| 7 | Suporte a áudio puro | ✅ | ✅ | ✅ |
| 8 | 9 formatos de exportação | ✅ | ✅ | ✅ |
| 9 | YouTube download | ✅ | ✅ | — |
| 10 | Identificação de falantes | ✅ | — | — |
| 11 | Legendas gravadas no vídeo | ✅ | ✅ | — |
| 12 | Banco de dados + histórico | ✅ | ✅ | ✅ |
| 13 | Busca full-text c/ timestamps | ✅ | ✅ | ✅ |
| 14 | Resumo AI (Ollama) | ✅ | ✅ | — |
| 15 | Detecção de capítulos | ✅ | ✅ | — |
| 16 | Estatísticas | ✅ | ✅ | ✅ |
| 17 | Editor de transcrição | — | ✅ | — |
| 18 | Mic em tempo real | ✅ | — | — |
| 19 | Pasta monitorada | ✅ | — | — |
| 20 | API REST | ✅ | — | ✅ |

---

## Requisitos opcionais

| Feature | Como instalar |
|---------|---------------|
| Diarização | `pip install pyannote.audio torch torchaudio` + token HuggingFace |
| Resumo/Capítulos | `brew install ollama && ollama serve && ollama pull llama3.2` |

---

## Dicas de precisão

1. Use `--preset accurate` ou `--preset max`
2. Especifique o idioma: `--language pt`
3. Use hot words: `--hotwords "termos nomes siglas"`
4. Use prompt: `--initial-prompt "Contexto do conteúdo"`
5. Se houver repetições: `--no-condition-previous`
