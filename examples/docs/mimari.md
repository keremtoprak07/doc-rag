# Sistem Mimarisi

Bu doküman, sipariş yönetim platformunun genel mimarisini özetler.

## Genel Bakış

Platform mikroservis mimarisiyle kurgulanmıştır. Dış istekler API ağ geçidi üzerinden karşılanır; arkada kimlik doğrulama servisi, sipariş servisi ve bildirim servisi çalışır. Her servis kendi veri deposundan sorumludur ve başka bir servisin veritabanına doğrudan erişmez.

## Veri Katmanı

Ana veritabanı olarak PostgreSQL 16 kullanılır. Önbellek ve kullanıcı oturumları Redis 7 üzerinde tutulur. Sipariş durumu değişiklikleri gibi olaylar RabbitMQ kuyruğuna yazılır ve bildirim servisi bu kuyruğu tüketir.

## Servisler Arası İletişim

Anlık yanıt gerektiren servisler arası çağrılar gRPC ile yapılır. Gecikmeye duyarlı olmayan işlemler RabbitMQ üzerinden asenkron olay olarak iletilir. Her gRPC çağrısı için zaman aşımı 3 saniyedir ve başarısız çağrılar en fazla 2 kez yeniden denenir.
