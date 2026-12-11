#!/bin/bash
# Copy a directory between two pirate nodes' local model PVCs through a shared NFS
# PVC (carry-shared), with one short pod per node (node-local PVCs are RWO).
#   bash nfs_copy.sh <src-node> <dst-node> <path under /data/home/code/carry-exp>
set -euo pipefail
SRC=$1 DST=$2 REL=$3
k() { kubectl --context pirate -n tomasruizt-pirate "$@"; }
k get pvc carry-shared > /dev/null 2>&1 || k apply -f - <<YAML
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: carry-shared}
spec:
  accessModes: [ReadWriteMany]
  storageClassName: nfs
  resources: {requests: {storage: 50Gi}}
YAML

copy() {  # node name command
    k delete pod "$2" --ignore-not-found > /dev/null
    k apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata: {name: $2}
spec:
  restartPolicy: Never
  nodeSelector: {kubernetes.io/hostname: $1}
  containers:
    - name: copy
      image: quay.io/rh-ee-lwilkins/vllm-envs-cuda@sha256:0c23e7a1522bf9909a4231177601b3d05a839c762fddde4d239b3f0e1f2841cd
      command: [bash, -c, "$3"]
      resources: {requests: {cpu: "2", memory: 4Gi}, limits: {cpu: "2", memory: 4Gi}}
      securityContext:
        allowPrivilegeEscalation: false
        capabilities: {drop: [ALL]}
        runAsNonRoot: true
        seccompProfile: {type: RuntimeDefault}
      volumeMounts:
        - {name: data, mountPath: /data}
        - {name: shared, mountPath: /shared}
  volumes:
    - {name: data, persistentVolumeClaim: {claimName: models-$1}}
    - {name: shared, persistentVolumeClaim: {claimName: carry-shared}}
YAML
    k wait --for=jsonpath='{.status.phase}'=Succeeded pod/"$2" --timeout=30m
    k logs "$2" | tail -n 2
    k delete pod "$2" > /dev/null
}

D=/data/home/code/carry-exp
copy "$SRC" nfs-copy-out "mkdir -p /shared/\$(dirname $REL) && rm -rf /shared/$REL && cp -a $D/$REL /shared/$REL && du -sh /shared/$REL"
copy "$DST" nfs-copy-in "mkdir -p $D/\$(dirname $REL) && rm -rf $D/$REL && cp -a /shared/$REL $D/$REL && du -sh $D/$REL"
