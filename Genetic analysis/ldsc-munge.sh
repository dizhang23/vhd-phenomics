# munge_ldsc.pbs

#PBS -N munge_ldsc
#PBS -l nodes=1:ppn=4
#PBS -l mem=4G
#PBS -j oe
#PBS -q default
#PBS -l walltime=2:00:00
#PBS -o munge_ldsc_z.log

source activate ldsc


cd /post-GWAS/61071-result


for i in *.linear
do
 /ldsc-master/munge_sumstats.py \
    --sumstats $i \
    --N 61071 \
    --snp ID \
    --p P \
    --a1 A1 \
    --a2 REF \
    --signed-sumstats T_STAT,0 \
    --chunksize 50000 \
    --merge-alleles /ldsc/zz.file/w_hm3.snplist \
    --out /ldsc/for-input/2-$i

done