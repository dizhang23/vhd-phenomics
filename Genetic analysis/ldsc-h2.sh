# check_ldsc.pbs

#PBS -N check_ldsc
#PBS -l nodes=1:ppn=4
#PBS -l mem=4G
#PBS -j oe
#PBS -q default
#PBS -l walltime=2:00:00
#PBS -o check_ldsc.log

source activate ldsc

cd /ldsc/for-input


for i in *.sumstats.gz
do
/ldsc-master/ldsc.py \
--h2 $i --ref-ld-chr /ldsc/zz.file/baseline2_v1.2/ \
--w-ld-chr /ldsc/zz.file/1000G_Phase3_weights_hm3_no_MHC/ \
--out /ldsc/ldsc-h2-result/${i%.sumstats.gz}
done