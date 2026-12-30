#!/bin/bash
# Run the start-up checks of the NGC image with their output on stderr, so that stdout holds nothing
# but the output of the command.
exec 3>&1 1>&2
exec /opt/nvidia/nvidia_entrypoint.sh /bin/bash -c 'exec "$@" 1>&3 3>&-' bash "$@"
