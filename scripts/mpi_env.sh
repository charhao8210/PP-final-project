# MPI 環境（make test 與實驗共用）：用 nova 上的 UCX 版 Open MPI 5.0.10，設定與 hw2 跨節點時相同。
# 跨節點時一般版 Open MPI 的 TCP 會選錯網卡（"accepted a TCP connection ... cannot find a corresponding process"）。
MPI_HOME=${MPI_HOME:-/opt/nova/openmpi/5.0.10-ucx}
export PATH=$MPI_HOME/bin:$PATH LD_LIBRARY_PATH=$MPI_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_pml=ucx OMPI_MCA_btl=self,sm,tcp UCX_TLS=tcp,sm,self OMPI_MCA_pml_ucx_tls=any OMPI_MCA_pml_ucx_devices=any
