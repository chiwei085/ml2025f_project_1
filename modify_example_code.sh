#!/usr/bin/env bash

PROJ="./CardiacSegV2"

# backup first
cp "$PROJ/setup_dir.py"      "$PROJ/setup_dir.py.bak"
cp "$PROJ/expers/infer.py"   "$PROJ/expers/infer.py.bak"
cp "$PROJ/expers/tune.py"    "$PROJ/expers/tune.py.bak"

sed -i "8s@.*@    os.makedirs(\"$PROJ/\"+data_dir, exist_ok=True)@"               "$PROJ/setup_dir.py"
sed -i "20s@.*@        os.makedirs(\"$PROJ/\"+model_exp_dir, exist_ok=True)@"     "$PROJ/setup_dir.py"
sed -i "29s@.*@        os.makedirs(\"$PROJ/\"+model_exp_dir, exist_ok=True)@"     "$PROJ/setup_dir.py"

sed -i "3s@.*@sys.path.append(\"$PROJ\")@"                                        "$PROJ/expers/infer.py"
sed -i "3s@.*@sys.path.append(\"$PROJ\")@"                                        "$PROJ/expers/tune.py"

sed -i "36s@.*@ray.init(runtime_env={\"working_dir\": \"$PROJ\"})@"               "$PROJ/expers/tune.py"
