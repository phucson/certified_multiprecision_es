set -e
export OPENBLAS_NUM_THREADS=1
for start in 0 50 100 150 200 250 300 350; do
  mkdir -p audit/mc$start
  START=$start python -u -c "import instrumented as f;f.run_suite3_crn_mc(2000,50,50,False,'audit/mc$start')" >audit/mc$start/log 2>&1 &
done
wait
