# Dağıtım Kılavuzu

Bu doküman, uygulamanın ortamlara nasıl dağıtıldığını anlatır.

## Ortamlar

Üç ortam bulunur: geliştirme, test ve üretim. Her ortam ayrı bir Kubernetes ad alanında çalışır ve kendi yapılandırma sırlarına sahiptir.

## CI/CD Hattı

Derleme ve testler GitHub Actions ile çalışır. Ana dala birleştirilen her değişiklik otomatik olarak test ortamına dağıtılır. Üretime dağıtım için sürüm yöneticisinin manuel onayı gerekir.

## Geri Alma

Dağıtımlar Kubernetes rolling update stratejisiyle yapılır. Sağlık kontrolü 5 dakika içinde başarılı olmazsa dağıtım otomatik olarak önceki sürüme geri alınır. Son 10 sürümün imajı geri dönüş için saklanır.
