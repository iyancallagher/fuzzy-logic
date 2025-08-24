import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# --- Definisi variabel fuzzy ---
tekanan_darah = ctrl.Antecedent(np.arange(80, 181, 1), 'tekanan_darah')
detak_jantung = ctrl.Antecedent(np.arange(50, 151, 1), 'detak_jantung')
berat_badan = ctrl.Antecedent(np.arange(40, 121, 1), 'berat_badan')
kesehatan = ctrl.Consequent(np.arange(0, 101, 1), 'kesehatan')

# Fungsi keanggotaan
tekanan_darah['rendah'] = fuzz.trimf(tekanan_darah.universe, [80, 90, 100])
tekanan_darah['normal'] = fuzz.trimf(tekanan_darah.universe, [95, 120, 135])
tekanan_darah['tinggi'] = fuzz.trimf(tekanan_darah.universe, [130, 150, 180])

detak_jantung['rendah'] = fuzz.trimf(detak_jantung.universe, [50, 60, 70])
detak_jantung['normal'] = fuzz.trimf(detak_jantung.universe, [65, 85, 100])
detak_jantung['tinggi'] = fuzz.trimf(detak_jantung.universe, [95, 120, 150])

berat_badan['kurus'] = fuzz.trimf(berat_badan.universe, [40, 50, 60])
berat_badan['normal'] = fuzz.trimf(berat_badan.universe, [55, 70, 85])
berat_badan['gemuk'] = fuzz.trimf(berat_badan.universe, [80, 100, 120])

kesehatan['buruk'] = fuzz.trimf(kesehatan.universe, [0, 25, 50])
kesehatan['sedang'] = fuzz.trimf(kesehatan.universe, [30, 50, 70])
kesehatan['baik'] = fuzz.trimf(kesehatan.universe, [60, 80, 100])

# --- Aturan Fuzzy ---
rule1 = ctrl.Rule(tekanan_darah['tinggi'] | detak_jantung['tinggi'] | berat_badan['gemuk'], kesehatan['buruk'])
rule2 = ctrl.Rule(tekanan_darah['normal'] & detak_jantung['normal'] & berat_badan['normal'], kesehatan['baik'])
rule3 = ctrl.Rule(tekanan_darah['rendah'] | detak_jantung['rendah'] | berat_badan['kurus'], kesehatan['sedang'])

# --- Sistem kontrol ---
kesehatan_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
kesehatan_sim = ctrl.ControlSystemSimulation(kesehatan_ctrl)

# Input contoh
tekanan_in = 140
detak_in = 100
berat_in = 120

kesehatan_sim.input['tekanan_darah'] = tekanan_in
kesehatan_sim.input['detak_jantung'] = detak_in
kesehatan_sim.input['berat_badan'] = berat_in

# Jalankan simulasi
kesehatan_sim.compute()

hasil = kesehatan_sim.output['kesehatan']
print(f"Nilai Health Index: {hasil:.2f}")

# --- Fungsi untuk menampilkan grafik dengan centroid ---
def plot_membership(var, input_value=None, title=""):
    plt.figure(figsize=(6,4))
    for term in var.terms:
        plt.plot(var.universe, var[term].mf, linewidth=1.5, label=term.capitalize())
    if input_value is not None:
        plt.axvline(input_value, color='k', linestyle='--', label=f'Input = {input_value:.2f}')
    plt.title(title)
    plt.xlabel(var.label.capitalize())
    plt.ylabel("Derajat Keanggotaan")
    plt.legend()
    plt.grid(True)
    plt.show()

# --- Plot setiap variabel ---
plot_membership(tekanan_darah, tekanan_in, "Fuzzy Membership - Tekanan Darah")
plot_membership(detak_jantung, detak_in, "Fuzzy Membership - Detak Jantung")
plot_membership(berat_badan, berat_in, "Fuzzy Membership - Berat Badan")
plot_membership(kesehatan, hasil, "Fuzzy Output - Kesehatan (Health Index)")
