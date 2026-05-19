# rg_ldsc.pbs

#PBS -N rg_ldsc
#PBS -l nodes=1:ppn=4
#PBS -l mem=4G
#PBS -j oe
#PBS -q default
#PBS -o rg_ldsc.log

source activate ldsc

#cd /ldsc/for-input

RG_DIR="/ldsc/ldsc-rg-result"
MUNGED_DIR="/ldsc/for-input"
PHENOS=("2ch_MADED" "2ch_MADES" "3ch_MADED" "3ch_MADES" "3ch_MADMS" "4ch_MADED" "4ch_MADES" "4ch_TADED" "4ch_TADES" "Alpha" "Beta" "Theta" "AMVT" "HMVT" "LAML" "Max_aorta" "Min_aorta" "Max_velocity" "Min_velocity" "Regurgitant_volume" "Regurgitation_fraction" "Stroke_volume" "Net_flow" "Aorta_area" "Aorta_perimeter")

echo "compute rg..."
for ((i = 0; i < ${#PHENOS[@]}; i++)); do
    for ((j = i + 1; j < ${#PHENOS[@]}; j++)); do
        P1=${PHENOS[$i]}
        P2=${PHENOS[$j]}
        OUT_FILE=$RG_DIR/${P1}_vs_${P2}_rg_z.log

        if [[ -f "$OUT_FILE" || -f "$RG_DIR/${P2}_vs_${P1}_rg.log" ]]; then
            echo "skip finished: ${P1} vs ${P2}"
            continue
        fi

        /public/home/ymy_group/zhangdi/software/ldsc-master/ldsc.py \
            --rg $MUNGED_DIR/2-phenome-61071.${P1}.glm.linear.sumstats.gz,$MUNGED_DIR/2-phenome-61071.${P2}.glm.linear.sumstats.gz \
            --ref-ld-chr /ldsc/zz.file/baseline2_v1.2/ \
            --w-ld-chr /ldsc/zz.file/1000G_Phase3_weights_hm3_no_MHC/ \
            --out $RG_DIR/${P1}_vs_${P2}_rg_z
    done
done
