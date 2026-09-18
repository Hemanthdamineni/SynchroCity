#!/bin/bash
# launch_pipeline.sh - Start all SynchroCity components
#
# Usage:
#   ./launch_pipeline.sh              # Start all components
#   ./launch_pipeline.sh --demo       # Start with demo data
#   ./launch_pipeline.sh --stop       # Stop all components
#   ./launch_pipeline.sh --status     # Check component status

set -e

# Configuration
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
STREAMING_PORT=5000
DASHBOARD_PORT=8080
STREAMLIT_PORT=8501
UNITY_PORT=25002

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0  # Port in use
    fi
    return 1  # Port free
}

start_streaming_server() {
    log_info "Starting streaming server on port $STREAMING_PORT..."
    cd "$PROJECT_ROOT/Webpage"

    if check_port $STREAMING_PORT; then
        log_warn "Port $STREAMING_PORT already in use, skipping"
        return
    fi

    if [[ "$1" == "--demo" ]]; then
        python3 streaming_server.py --demo --port $STREAMING_PORT --unity-port $UNITY_PORT &
    else
        python3 streaming_server.py --port $STREAMING_PORT --unity-port $UNITY_PORT &
    fi
    echo $! > /tmp/synchrocity_streaming.pid
    sleep 1
    log_info "Streaming server started (PID: $(cat /tmp/synchrocity_streaming.pid))"
}

start_dashboard() {
    log_info "Starting dashboard on port $DASHBOARD_PORT..."
    cd "$PROJECT_ROOT/Webpage"

    if check_port $DASHBOARD_PORT; then
        log_warn "Port $DASHBOARD_PORT already in use, skipping"
        return
    fi

    python3 -m http.server $DASHBOARD_PORT &
    echo $! > /tmp/synchrocity_dashboard.pid
    log_info "Dashboard started at http://localhost:$DASHBOARD_PORT"
}

stop_all() {
    log_info "Stopping all SynchroCity components..."

    for pidfile in /tmp/synchrocity_*.pid; do
        if [ -f "$pidfile" ]; then
            pid=$(cat "$pidfile")
            if kill -0 "$pid" 2>/dev/null; then
                kill "$pid" 2>/dev/null || true
                log_info "Stopped process $pid"
            fi
            rm -f "$pidfile"
        fi
    done

    log_info "All components stopped"
}

check_status() {
    echo "SynchroCity Component Status"
    echo "============================"

    for service in "Streaming Server:$STREAMING_PORT" "Dashboard:$DASHBOARD_PORT" "Streamlit:$STREAMLIT_PORT"; do
        name="${service%%:*}"
        port="${service##*:}"

        if check_port $port; then
            echo -e "  $name: ${GREEN}RUNNING${NC} (port $port)"
        else
            echo -e "  $name: ${RED}STOPPED${NC} (port $port)"
        fi
    done
}

# Main
case "${1:-}" in
    --stop)
        stop_all
        ;;
    --status)
        check_status
        ;;
    --demo)
        log_info "Starting in DEMO mode..."
        start_streaming_server --demo
        start_dashboard
        check_status
        echo ""
        log_info "Dashboard: http://localhost:$DASHBOARD_PORT"
        log_info "Streaming API: http://localhost:$STREAMING_PORT/api/stats"
        ;;
    *)
        start_streaming_server
        start_dashboard
        check_status
        echo ""
        log_info "Dashboard: http://localhost:$DASHBOARD_PORT"
        log_info "Streaming API: http://localhost:$STREAMING_PORT/api/stats"
        ;;
esac
