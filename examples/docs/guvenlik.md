# Güvenlik Politikası

Bu doküman, platformda uygulanan temel güvenlik kontrollerini tanımlar.

## Kimlik Doğrulama

Kullanıcı kimlik doğrulaması OAuth 2.0 ve OpenID Connect ile yapılır. Erişim jetonları (JWT) 15 dakika geçerlidir; yenileme jetonlarının ömrü ise 7 gündür. Yönetici hesapları için çok faktörlü doğrulama (MFA) zorunludur.

## Veri Şifreleme

Ağ üzerinden aktarılan tüm veriler TLS 1.3 ile korunur. Veritabanındaki durağan veriler AES-256 ile şifrelenir. Şifreleme anahtarları anahtar yönetim servisinde saklanır ve her 90 günde bir döndürülür.

## Olay Müdahalesi

Tespit edilen güvenlik olayları en geç 1 saat içinde güvenlik ekibine bildirilir. Denetim kayıtları 12 ay boyunca saklanır ve yalnızca yetkili personel tarafından okunabilir.
