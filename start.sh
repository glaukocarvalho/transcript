#!/bin/bash
# ============================================
# Video Transcription Tool v2.0 - Launcher
# ============================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo ""
echo -e "${GREEN}🎤 Video Transcription Tool v2.0${NC}"
echo "==================================="
echo ""

# Create or activate venv
if [ ! -d "$VENV_DIR" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    echo -e "${YELLOW}Installing dependencies...${NC}"
    pip install -r "$SCRIPT_DIR/requirements.txt" --quiet
    echo -e "${GREEN}✓ Dependencies installed${NC}"
else
    source "$VENV_DIR/bin/activate"
fi

# Verify key dependencies
if ! python -c "import faster_whisper, streamlit" 2>/dev/null; then
    echo -e "${YELLOW}Installing missing dependencies...${NC}"
    pip install -r "$SCRIPT_DIR/requirements.txt" --quiet
    echo -e "${GREEN}✓ Dependencies installed${NC}"
fi

MODE="${1:-web}"

case "$MODE" in
    web|app)
        echo -e "${GREEN}✓ Starting web interface...${NC}"
        echo ""
        cd "$SCRIPT_DIR"
        streamlit run app.py --server.headless=false
        ;;
    api)
        echo -e "${GREEN}✓ Starting API server on port ${2:-8000}...${NC}"
        echo ""
        cd "$SCRIPT_DIR"
        python api.py
        ;;
    *)
        echo "Usage: ./start.sh [web|api]"
        echo "  web  - Open Streamlit web interface (default)"
        echo "  api  - Start FastAPI REST server"
        ;;
esac
