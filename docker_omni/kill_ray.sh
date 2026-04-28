LOCAL_WORKDIR=/data/
HOST_PORT=8901
CONTAINER_PORT=80
docker run --gpus all --name qwen3-omni1 \
    -v /var/run/docker.sock:/var/run/docker.sock -p $HOST_PORT:$CONTAINER_PORT \
    --mount type=bind,source=$LOCAL_WORKDIR,target=/data/ \
    --shm-size=4gb \
    -it qwenllm/qwen3-omni:3-cu124