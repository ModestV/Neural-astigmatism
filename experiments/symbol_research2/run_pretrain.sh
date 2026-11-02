#!/bin/bash
# Ждет, пока другие обучения (ft_runner, ultralytics) не закончатся, затем обучает P.
# Серия S1 состоит из подряд идущих запусков с паузой в миллисекунды между ними, поэтому проверка
# частая (0.1 с) и требует двух пустых проверок подряд; скрипт серии (wait_idle) после старта
# m_pretrain сам ждет окончания обучения P.
cd "$(dirname "$0")"
EPOCHS=${1:-15}
quiet=0
while [ $quiet -lt 2 ]; do
  if pgrep -f "ft_runner.py|ultralytics" >/dev/null; then quiet=0; sleep 0.1; else quiet=$((quiet+1)); sleep 0.1; fi
done
echo "start $(date)"
../symbol_research/.venv/bin/python m_pretrain.py --epochs "$EPOCHS"
echo "end $(date)"
