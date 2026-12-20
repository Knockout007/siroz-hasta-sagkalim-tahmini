Siroz Hastalarında Sağkalım Durumu Tahmini

Bu projede primer biliyer siroz (PBC) hastalarının klinik ve laboratuvar
verilerinden, hastanın takip sonundaki durumunu tahmin etmeye çalıştım.

Hedef değişkenin üç sınıfı var: C (takip sonunda hayatta), CL (karaciğer
nakliyle hayatta) ve D (takip süresinde ölüm). Aynı ön işleme ve aynı
doğrulama düzeniyle beş farklı sınıflandırma algoritmasını karşılaştırdım.


Veri seti:

UCI Machine Learning Repository'deki "Cirrhosis Patient Survival Prediction"
veri setini kullandım (id 878). Veri, Mayo Clinic'in 1974-1984 yılları
arasında yürüttüğü PBC çalışmasından geliyor. 418 hasta ve 20 sütun var.
(https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset-1)

Sütunlar yaş, cinsiyet, ilaç grubu, klinik bulgular (asit, hepatomegali,
örümcek anjiyom, ödem), laboratuvar değerleri ve hastalık evresinden
oluşuyor. İlaç denemesine katılmayan 106 hastada birçok ölçüm eksik.


Yöntem:

ID sütununu ve takip süresini gösteren N_Days sütununu çıkardım. N_Days
sonuca bağlı bir değer olduğu için modelde kalırsa veri sızıntısı olur.
Yaşı günden yıla çevirdim. Eksik sayısal değerleri medyanla doldurdum,
eksik kategorik değerler için ayrı bir "Bilinmiyor" kategorisi kullandım.
Çarpık laboratuvar değerlerine log dönüşümü uyguladım, sayısal değişkenleri
standartlaştırdım ve kategorik değişkenleri one-hot kodladım. Bütün bu
adımlar bir scikit-learn pipeline içinde ve yalnızca eğitim verisi üzerinde
öğreniliyor.

Karşılaştırdığım modeller: Lojistik Regresyon, KNN, SVM, Random Forest ve
Gradient Boosting. Veriyi sınıf oranlarını koruyarak %80 eğitim, %20 test
olarak ayırdım. Hiperparametreleri 5 katlı çapraz doğrulama ile GridSearchCV
kullanarak seçtim. Sınıflar dengesiz olduğu için ana metrik olarak macro F1
kullandım; bunun yanında accuracy, precision, recall ve ROC-AUC değerlerine
de baktım.


Sonuçlar:

Modeller test verisi (84 hasta) üzerinde karşılaştırıldı.

Model                 Accuracy   Macro F1   ROC-AUC
Random Forest         0.74       0.57       0.71
XGBoost               0.73       0.50       0.72
SVM                   0.70       0.51       0.73
KNN                   0.68       0.45       0.67
Lojistik Regresyon    0.65       0.52       0.78

En iyi sonucu Random Forest verdi. CL (nakil) sınıfında yalnızca 25 hasta
olduğu için modeller bu sınıfı tahmin etmekte zorlandı. "N_Days" sütunu veri
sızıntısına yol açtığı için modele dahil edilmedi.

Tüm grafikler ciktilar/grafikler, tablolar ciktilar/tablolar klasöründe.


Kurulum ve çalıştırma:

Python 3.10 veya üstü gerekiyor. Proje klasöründe bir terminal açıp şu
komutları çalıştırın:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Notebook'lar notebook klasöründe ve şu sırayla çalıştırılmalı:

    01_veri_inceleme.ipynb         veriyi inceler.
    02_veri_on_isleme.ipynb        veriyi hazırlar, veri/islenmis altına kaydeder.
    03_lojistik_regresyon.ipynb
    04_svm.ipynb
    05_random_forest.ipynb
    06_xgboost.ipynb
    07_knn.ipynb
    08_karsilastirma.ipynb         beş modelin sonuçlarını karşılaştırır.

Sonra her bir notebook'u açın, kernel olarak .venv'i seçin ve
"Run All" ile çalıştırın. 03-07 arasındaki model notebook'ları birbirinden bağımsız,
08 ise beşinin de çalışmış olmasını bekliyor. Ortak ayarlar ve fonksiyonlar
notebook/ortak.py dosyasında. Her notebook'un son hücresi bir kontrol
hücresi; "Kontrol geçti: ...!" yazıyorsa o notebook sorunsuz çalışmış demektir.

Veri proje ile birlikte veri/ham/siroz.csv olarak geliyor. Dosya silinirse
01 numaralı notebook veriyi UCI'den otomatik olarak yeniden indirir.
Grafikler ciktilar/grafikler, tablolar ciktilar/tablolar klasörüne yazılır.

EK NOT: Colab'de çalıştırmak için yeni bir notebook açıp aşağıdaki kodu tek hücreye
yapıştırmanız yeterli. Proje GitHub'dan indirilir, kütüphaneler kurulur ve
8 notebook sırayla çalıştırılır:

    !git clone https://github.com/Knockout007/siroz-hasta-sagkalim-tahmini.git
    %cd siroz-hasta-sagkalim-tahmini
    !pip install -q -r requirements.txt
    !for f in notebook/0*.ipynb; do echo "== $f"; jupyter nbconvert --to notebook --execute --inplace "$f" 2>&1 | tail -1; done

Rastgele işlemlerin hepsinde "RANDOM_STATE = 42" kullanıldığı için sonuçlar
her çalıştırmada aynı çıkar.


Klasörler:

    veri/ham              ham veri.
    veri/islenmis         hazırlanmış eğitim ve test verisi.
    notebook              notebook'lar ve ortak.py.
    ciktilar/grafikler    grafikler.
    ciktilar/tablolar     metrik tabloları.


Kaynaklar:

Dickson, E. R., Grambsch, P. M., Fleming, T. R., Fisher, L. D., & Langworthy, A.
(1989). Prognosis in primary biliary cirrhosis: Model for decision making.
Hepatology, 10(1), 1-7.

Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python.
Journal of Machine Learning Research, 12, 2825-2830.