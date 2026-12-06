#!/usr/bin/env bash
# Remove exited containers and dangling images (no-op when there are none)
docker ps -a -f status=exited -q | xargs -r docker rm
docker images -f "dangling=true" -q | xargs -r docker rmi
