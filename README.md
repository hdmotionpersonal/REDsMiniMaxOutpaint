# Red'sMiniMaxOutpaint

Редактор расширения холста для MiniMax H3 Ref2VA в ComfyUI. Принимает `VIDEO` или `IMAGE`, готовит маски и возвращает совместный аудио-видео латент `av_latent` типа `LATENT`.

## Установка

Нужны ComfyUI с поддержкой MiniMax H3, [H3 Audio T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8) с нодами ReFrame и [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) с MiniMax Low VRAM Attention и Chunk Feed Forward. Установите зависимости этих пакетов в окружение ComfyUI.

Из папки ComfyUI выполните

```sh
git clone https://github.com/hdmotionpersonal/RedsMiniMaxOutpaint.git custom_nodes/RedsMiniMaxOutpaint
```

Перезапустите ComfyUI и обновите страницу. В поиске введите `Red'sMiniMaxOutpaint`. Модели в репозиторий не входят.

## Работа с редактором

1. Подключите ровно один вход. Для Load Video используйте `video`. Для Load Image или батча VHS Load Video используйте `images`. Для батча задайте фактический fps вручную или подключите его из Video Info.
2. Выберите `Preview` в `mode_select` и нажмите Run. Нода покажет первый кадр. Ползунок под ним листает кадры. Эта ветка останавливает вычисление перед сэмплингом. У других выходных нод графа могут быть свои задачи.
3. Тяните границы и углы бирюзовой рамки или введите `left`, `right`, `top`, `bottom` в пикселях. Исходник остаётся в своём разрешении. Reset обнуляет поля. Snap 32 добавляет недостающие пиксели справа и снизу. Оранжевая рамка означает неподходящий размер или отсутствие расширения.
4. Задайте ширину полосы внутри исходника в `feather_px` и силу в `feather_strength` (0–100%). Например, 64 px при 50% дают заход на 32 px. Полоса появляется только со стороны добавленного пространства. Ноль отключает заход.
5. Проверьте модели и промпт, выберите `Sample`, нажмите Run. Подключите выход к Save MiniMax H3 AV Latent или LTXVSeparateAVLatent. После смены источника повторите Preview. Миниатюры JPEG хранятся в temp/reds_outpaint. В расчёт идут исходные кадры.

## Модели и настройки

| Папка models | Предпочтительный файл |
| --- | --- |
| diffusion_models | minimax_h3_ref2va_pruned_int8_convrot.safetensors |
| loras | ReFrameVideo-H3-LoRA-v1.safetensors |
| loras | minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_20_bf16.safetensors |
| text_encoders | qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors |
| vae | minimax_h3_video_vae_fp16.safetensors |
| vae | minimax_h3_audio_vae_fp32.safetensors |

При отсутствии точного совпадения проверьте выбор вручную. Базовая LoRA действует в обоих режимах. Turbo добавляет вторую LoRA через T8 Compatibility Loader. Шаги по умолчанию — 12 с Turbo, 30 без него. По умолчанию используются BasicGuider, euler_ancestral, simple, denoise 1, seed 2, reference_width 984, attention 8, FFN 8 / 4096. Внешний `custom_sampler` заменяет выбор сэмплера, `custom_sigmas` заменяет scheduler, steps и denoise.

## Ограничения

- Нужны 24 fps и итоговый холст, кратный 32 px по каждой оси. Автоматического ретайма нет. Один IMAGE считается клипом из одного кадра. T8 повторяет последний кадр до сетки 17n + 5, минимум 5. Результат остаётся AV-латентом. Для коротких клипов качество не проверено.
- Золотистая полоса показывает заданный градиент. T8 переводит ненулевую альфу в маску ячеек 32 × 32. Близкие значения могут дать одинаковые ячейки. Для точного плавного смешивания и восстановления оригинальных пикселей нужен композит после декодирования. Исходная звуковая дорожка в AV-латент не копируется.
- Видеобатч и расширенный холст занимают оперативную память. Для проверки начните с короткого фрагмента.

## Проверка

Запустите Python из окружения ComfyUI командой `python tests/check.py /path/to/ComfyUI`. Тест проверяет миниатюры, геометрию масок и их обработку установленным T8 на CPU. Веса моделей и диффузия для него не нужны.
