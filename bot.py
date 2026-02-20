from google.colab import files
import telebot
import pytesseract
import cv2
pytesseract.pytesseract.tesseract_cmd = (r'/usr/bin/tesseract')

#TOKEN = '8126602644:AAFMa2W8U3tL0A84L1ALQyqt7wmrs2q5z8Y'
TOKEN = '8237627715:AAFAF8Rjr-gbLk0hj-eHrPN8bBKiDFqLGy8'

bot = telebot.TeleBot(TOKEN)



@bot.message_handler(commands=['start', 'help'])
def welcome(msg):
    bot.reply_to(msg, "Привет! Чтобы получить решение, используй команду /photo и отправь фото примера, или используй команду /text и напечатай пример на клавиатуре. ")


@bot.message_handler(commands=['text'])
def text(message):
    print(message)
    bot.send_message(message.chat.id, "Жду твою задачу!")
    bot.register_next_step_handler(message, answerAI)
    answerAI = wlrm(message.text)
    bot.reply_to(message, answerAI)



@bot.message_handler(commands=['photo'])
def photo(message):
    bot.send_message(message.chat.id, "Жду твою задачу!")
    @bot.message_handler(content_types=['photo'])
    def handle_photo(message):
        photo = message.photo[-1]
        file_info = bot.get_file(photo.file_id)
        downloaded_file = bot.download_file(file_info.file_path)
        save_path = 'photo.png'
        with open(save_path, 'wb') as new_file:
            new_file.write(downloaded_file)


        import requests
        import os
        from mistralai import Mistral


        def chatAI(text):

            model = "mistral-large-latest"

            client = Mistral(api_key= "2QOIKSyg6R6ehnxUIhGr5NWOdeNlZ4GJ")
            chat_response = client.chat.complete( model= model,
                messages = [
                    {
                        "role": "user",
                        "content": "Ответь пожалуйста и затем убери форматирование  LATEX  НАПРИМЕР {frac} всё и напиши просто текстом обьяснения решения этого уравнения, в конце напиши ответ максимально просто" + text,
                    },
                ]
            )
            return chat_response.choices[0].message.content


        from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
        import numpy as np
        from google.colab import files
        import matplotlib.pyplot as plt
        import cv2
        import os
        from datetime import datetime
        from scipy.ndimage import binary_closing, binary_opening

        def preprocess_image_for_text(img):
            if img.mode != 'RGB':
                img = img.convert('RGB')

            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(2.0)

            img = img.filter(ImageFilter.MedianFilter(size=3))

            img_array = np.array(img)

            try:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                gray = clahe.apply(gray)

                blurred = cv2.GaussianBlur(gray, (5, 5), 0)

                binary = cv2.adaptiveThreshold(
                    blurred,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV,
                    blockSize=15,
                    C=5
                )

                kernel = np.ones((2,2), np.uint8)
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            except Exception as e:
                print(f"OpenCV adaptive threshold не сработал, использую Otsu: {e}")
                img_gray = img.convert('L')
                img_array_gray = np.array(img_gray)
                blur = cv2.GaussianBlur(img_array_gray, (5, 5), 0)
                _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            structure = np.ones((3, 3), dtype=bool)
            binary_bool = binary > 0
            binary_bool = binary_opening(binary_bool, structure=structure)
            binary_bool = binary_closing(binary_bool, structure=np.ones((2, 2), dtype=bool))
            binary = (binary_bool * 255).astype(np.uint8)

            return binary

        def remove_background(img):
            binary = preprocess_image_for_text(img)

            white_bg = Image.new('RGB', img.size, 'white')
            draw = ImageDraw.Draw(white_bg)

            rows, cols = np.where(binary > 0)

            for y, x in zip(rows, cols):
                draw.point((x, y), fill='black')

            white_bg = white_bg.filter(ImageFilter.SMOOTH_MORE)
            enhancer = ImageEnhance.Contrast(white_bg)
            white_bg = enhancer.enhance(2.0)

            return white_bg, binary

        def clean_single_character(char_img):
            try:
                if char_img.mode != 'RGB':
                    char_img = char_img.convert('RGB')

                enhancer = ImageEnhance.Contrast(char_img)
                char_img = enhancer.enhance(2.0)

                char_img = char_img.filter(ImageFilter.MedianFilter(size=3))

                img_array = np.array(char_img)

                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

                binary = cv2.adaptiveThreshold(
                    gray,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV,
                    blockSize=11,
                    C=3
                )

                kernel = np.ones((2,2), np.uint8)
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)

                    mask = np.zeros_like(binary)
                    cv2.drawContours(mask, [largest_contour], -1, 255, -1)

                    binary = cv2.bitwise_and(binary, binary, mask=mask)

                white_bg = Image.new('RGB', char_img.size, 'white')
                draw = ImageDraw.Draw(white_bg)

                rows, cols = np.where(binary > 0)
                for y, x in zip(rows, cols):
                    draw.point((x, y), fill='black')

                white_bg = white_bg.filter(ImageFilter.SMOOTH_MORE)
                enhancer = ImageEnhance.Contrast(white_bg)
                white_bg = enhancer.enhance(2.0)

                return white_bg

            except Exception as e:
                print(f"Ошибка при очистке символа: {e}")
                return char_img

        def find_text_lines(dark_pixels, img_size):
            row_sums = np.sum(dark_pixels, axis=1)

            row_threshold = max(10, np.mean(row_sums) * 0.3)
            rows_with_text = np.where(row_sums > row_threshold)[0]

            if len(rows_with_text) == 0:
                return []

            lines = []
            current_line_start = rows_with_text[0]
            current_line_end = rows_with_text[0]
            min_gap = img_size[1] * 0.02

            for i in range(1, len(rows_with_text)):
                if rows_with_text[i] - rows_with_text[i-1] > min_gap:
                    line_height = current_line_end - current_line_start
                    if line_height > 5:
                        lines.append((current_line_start, current_line_end))
                    current_line_start = rows_with_text[i]
                    current_line_end = rows_with_text[i]
                else:
                    current_line_end = rows_with_text[i]

            line_height = current_line_end - current_line_start
            if line_height > 5:
                lines.append((current_line_start, current_line_end))

            filtered_lines = []
            for line_start, line_end in lines:
                line_region = dark_pixels[line_start:line_end+1, :]
                col_sums = np.sum(line_region, axis=0)
                text_width = np.sum(col_sums > 2)

                if text_width > img_size[0] * 0.1:
                    filtered_lines.append((line_start, line_end))

            return filtered_lines

        def find_characters_in_line(line_img, line_start, line_end, img_width):
            col_sums = np.sum(line_img, axis=0)

            mean_chars = np.mean(col_sums[col_sums > 0]) if np.any(col_sums > 0) else 0
            threshold = max(2, mean_chars * 0.3)

            cols_with_text = np.where(col_sums > threshold)[0]

            if len(cols_with_text) == 0:
                return []

            bounds = []
            char_start = cols_with_text[0]

            temp_bounds = []

            for i in range(1, len(cols_with_text)):
                gap = cols_with_text[i] - cols_with_text[i-1]

                if gap > 5:
                    char_end = cols_with_text[i-1]
                    char_width = char_end - char_start
                    temp_bounds.append((char_start, char_end, char_width))
                    char_start = cols_with_text[i]

            char_end = cols_with_text[-1]
            char_width = char_end - char_start
            temp_bounds.append((char_start, char_end, char_width))

            if temp_bounds:
                avg_char_width = np.mean([b[2] for b in temp_bounds])

                merged_bounds = []
                i = 0
                while i < len(temp_bounds):
                    current_start, current_end, current_width = temp_bounds[i]

                    if i < len(temp_bounds) - 1:
                        next_start, next_end, next_width = temp_bounds[i + 1]
                        gap = next_start - current_end

                        if gap < avg_char_width * 0.3:
                            current_end = next_end
                            i += 1

                    merged_bounds.append((current_start, current_end))
                    i += 1

                temp_bounds = merged_bounds

            for char_start, char_end in temp_bounds:
                if char_end - char_start > 3:
                    bounds.append((
                        char_start,
                        line_start,
                        char_end,
                        line_end
                    ))

            return bounds

        def process_image(img):


            processed_img, binary = remove_background(img)

            gray = processed_img.convert('L')
            img_array = np.array(gray)

            threshold = 200
            dark_pixels = img_array < threshold

            lines = find_text_lines(dark_pixels, img.size)

            print(f"Найдено строк: {len(lines)}")

            if len(lines) == 0:

                threshold = 250
                dark_pixels = img_array < threshold
                lines = find_text_lines(dark_pixels, img.size)
                print(f"Найдено строк: {len(lines)}")

            all_bounds = []

            for line_index, (line_start, line_end) in enumerate(lines):
                line_start = max(0, line_start - 1)
                line_end = min(img.size[1] - 1, line_end + 1)

                line_img = dark_pixels[line_start:line_end+1, :]

                char_bounds = find_characters_in_line(line_img, line_start, line_end, img.size[0])

                line_height = line_end - line_start
                filtered_bounds = []

                for x1, y1, x2, y2 in char_bounds:
                    char_height = y2 - y1
                    char_width = x2 - x1

                    if char_height > line_height * 0.3 and char_width > 2:
                        aspect_ratio = char_width / char_height if char_height > 0 else 0
                        if 0.1 < aspect_ratio < 5.0:
                            filtered_bounds.append((x1, y1, x2, y2))

                all_bounds.extend(filtered_bounds)

                if filtered_bounds:
                    print(f"  Строка {line_index + 1}: {len(filtered_bounds)} символов")

            all_bounds.sort(key=lambda b: (b[1], b[0]))

            return processed_img, binary, all_bounds

        def save_characters(processed_img, all_bounds, img_name):
            if not all_bounds:
                print("Нет символов для сохранения")
                return None

            print("\nСохранение символов...")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = "extracted_characters"
            os.makedirs(folder_name, exist_ok=True)

            target_size = 128
            print(f"Размер символов: {target_size}x{target_size}px (фиксированный)")

            saved_count = 0
            for i, (x1, y1, x2, y2) in enumerate(all_bounds):
                try:
                    char_img = processed_img.crop((x1, y1, x2, y2))

                    char_img_cleaned = clean_single_character(char_img)

                    new_img = Image.new('RGB', (target_size, target_size), color='white')

                    char_width = char_img_cleaned.width
                    char_height = char_img_cleaned.height

                    scale = min((target_size - 10) / max(char_width, 1), (target_size - 10) / max(char_height, 1))
                    new_width = max(1, int(char_width * scale))
                    new_height = max(1, int(char_height * scale))

                    char_img_resized = char_img_cleaned.resize((new_width, new_height), Image.Resampling.LANCZOS)

                    x_offset = (target_size - new_width) // 2
                    y_offset = (target_size - new_height) // 2

                    new_img.paste(char_img_resized, (x_offset, y_offset))

                    filename = f"char_{i+1:03d}.png"
                    filepath = os.path.join(folder_name, filename)

                    new_img.save(filepath)
                    saved_count += 1

                    if (i + 1) % 10 == 0:
                        print(f"  Сохранено {i+1}/{len(all_bounds)} символов")

                except Exception as e:
                    print(f"Ошибка при сохранении символа {i+1}: {e}")

            print(f"Сохранено {saved_count} символов в папку '{folder_name}'")


            info_file = os.path.join(folder_name, "lines_info.txt")
            with open(info_file, 'w') as f:
                f.write(f"Всего символов: {len(all_bounds)}\n")
                f.write(f"Размер символов: {target_size}x{target_size} (фиксированный)\n")
                f.write(f"Дополнительная обработка: Да (каждый символ очищен)\n\n")

                if all_bounds:
                    current_y = all_bounds[0][1]
                    line_num = 1
                    line_chars = []

                    for x1, y1, x2, y2 in all_bounds:
                        if abs(y1 - current_y) > 20:
                            f.write(f"Строка {line_num}: {len(line_chars)} символов\n")
                            f.write(f"  Позиции: {line_chars}\n\n")
                            line_num += 1
                            line_chars = []
                            current_y = y1

                        line_chars.append(f"({x1},{y1})-({x2},{y2})")

                    if line_chars:
                        f.write(f"Строка {line_num}: {len(line_chars)} символов\n")
                        f.write(f"  Позиции: {line_chars}\n")



            example_folder = os.path.join(folder_name, "cleaning_examples")


            if os.path.exists(example_folder):
                import shutil
                shutil.rmtree(example_folder)
                print(f"Очищена папка: {example_folder}")


            os.makedirs(example_folder, exist_ok=True)

            n_examples = min(5, len(all_bounds))
            for i in range(n_examples):
                x1, y1, x2, y2 = all_bounds[i]
                char_img_before = processed_img.crop((x1, y1, x2, y2))
                char_img_after = clean_single_character(char_img_before)

                char_img_before.save(os.path.join(example_folder, f"before_{i+1}.png"))
                char_img_after.save(os.path.join(example_folder, f"after_{i+1}.png"))

            print(f"Сохранены {n_examples} новых примеров очистки в папке: cleaning_examples")

            return folder_name

        def display_results(original_img, processed_img, binary, all_bounds):
            draw_img = processed_img.copy()
            draw = ImageDraw.Draw(draw_img)

            colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'cyan']

            if all_bounds:
                current_y = all_bounds[0][1]
                color_idx = 0

                for x1, y1, x2, y2 in all_bounds:
                    if abs(y1 - current_y) > 20:
                        color_idx = (color_idx + 1) % len(colors)
                        current_y = y1

                    draw.rectangle([x1, y1, x2, y2], outline=colors[color_idx], width=2)

            plt.figure(figsize=(15, 10))

            plt.subplot(2, 2, 1)
            plt.imshow(original_img)
            plt.title("Оригинал")
            plt.axis('off')

            plt.subplot(2, 2, 2)
            plt.imshow(processed_img)
            plt.title("После обработки (белый фон)")
            plt.axis('off')

            plt.subplot(2, 2, 3)
            plt.imshow(binary, cmap='gray')
            plt.title("Бинаризация")
            plt.axis('off')

            plt.subplot(2, 2, 4)
            plt.imshow(draw_img)
            plt.title(f"Найдено символов: {len(all_bounds)}")
            plt.axis('off')

            plt.tight_layout()
            plt.show()

            if all_bounds:
                print("\nСимволы по строкам:")
                current_y = all_bounds[0][1]
                line_num = 1
                line_chars = []

                for x1, y1, x2, y2 in all_bounds:
                    if abs(y1 - current_y) > 20:
                        print(f"Строка {line_num}: {len(line_chars)} символов")
                        line_num += 1
                        line_chars = []
                        current_y = y1

                    line_chars.append(f"{len(line_chars)+1}")

                if line_chars:
                    print(f"Строка {line_num}: {len(line_chars)} символов")

        print("=" * 50)
        print("ПРОГРАММА ДЛЯ ВЫДЕЛЕНИЯ СИМВОЛОВ ИЗ СТРОК ТЕКСТА")
        print("=" * 50)

        print("\n1. Загрузите изображение:")
        print("   - Нажмите кнопку 'Choose Files'")
        print("   - Выберите изображение с текстом")
        print("-" * 30)

        try:
            filename = "photo.png"

            if not os.path.exists(filename):
                print(f"Файл {filename} не найден!")
                print("   Убедитесь, что файл 'photo.png' находится в текущей директории Colab")
            else:
                print(f"Файл найден: {filename}")

                img = Image.open(filename)
                print(f"   Размер: {img.size[0]}x{img.size[1]} пикселей")

                print("\n2. Начинаю обработку...")
                print("-" * 30)


                processed_img, binary, bounds = process_image(img)

                # if len(bounds) == 0:
                #     print("Текст не найден на изображении!")
                #     print("Попробуйте:")
                #     print("   - Изображение с более контрастным текстом")
                #     print("   - Текст должен быть темнее фона")
                #     print("   - Увеличьте контрастность изображения")
                # else:
                #     print(f"Найдено символов: {len(bounds)}")

                    print("\n3. Результаты обработки:")
                    print("-" * 30)
                    display_results(img, processed_img, binary, bounds)

                    print("\n4. Сохранение результатов:")
                    print("-" * 30)
                    folder_name = save_characters(processed_img, bounds, filename)

                    if folder_name:
                        print("\n" + "=" * 50)
                        print("ОБРАБОТКА ЗАВЕРШЕНА УСПЕШНО!")
                        print("=" * 50)
                        print(f"\nПапка с результатами: '{folder_name}'")
                        print(f"Всего символов: {len(bounds)}")
                        print(f"Дополнительная очистка: Применена к каждому символу")
                        print("\nСкачать результаты:")
                        print(f'   !zip -r "{folder_name}.zip" "{folder_name}"')
                        print('   from google.colab import files')
                        print(f'   files.download("{folder_name}.zip")')

        except Exception as e:
            print(f"Ошибка: {e}")
            import traceback
            traceback.print_exc()







        import torch
        import torch.nn.functional as F
        from torchvision import transforms, models
        from PIL import Image
        import os
        import glob

        itog_str = ""


        CHECKPOINT_PATH = "best_model_ever.pth"
        IMG_FOLDER = "extracted_characters"
        IMG_SIZE = 128


        def load_model(checkpoint_path):

            if not os.path.exists(checkpoint_path):
                print(f"Файл не найден: {checkpoint_path}")
                return None, None, None

            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')


                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                else:
                    state_dict = checkpoint


                if 'config' in checkpoint and 'classes' in checkpoint['config']:
                    classes = checkpoint['config']['classes']
                elif 'classes' in checkpoint:
                    classes = checkpoint['classes']
                else:
                    classes = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
                               'add', 'dec', 'div', 'eq', 'mul', 'sub', 'x', 'y', 'z']


                if 'config' in checkpoint and 'img_size' in checkpoint['config']:
                    img_size = checkpoint['config']['img_size']
                elif 'img_size' in checkpoint:
                    img_size = checkpoint['img_size']
                else:
                    img_size = IMG_SIZE


                model = models.efficientnet_b0(pretrained=False)
                in_features = model.classifier[1].in_features
                model.classifier = torch.nn.Sequential(
                    torch.nn.Dropout(p=0.3),
                    torch.nn.Linear(in_features, 512),
                    torch.nn.ReLU(),
                    torch.nn.BatchNorm1d(512),
                    torch.nn.Dropout(p=0.2),
                    torch.nn.Linear(512, len(classes))
                )

                model.load_state_dict(state_dict)
                model.eval()

                return model, classes, img_size

            except Exception as e:
                print(f"Ошибка: {e}")
                return None, None, None


        def predict_image(model, classes, img_size, image_path):

            if not os.path.exists(image_path):
                print(f"Изображение не найдено: {image_path}")
                return None, None

            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                print(f"Ошибка при загрузке изображения: {e}")
                return None, None


            transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

            try:
                image_tensor = transform(image).unsqueeze(0)
            except Exception as e:
                print(f"Ошибка при трансформации: {e}")
                return None, None


            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
                predicted_class = classes[predicted_idx.item()]
                confidence_percent = confidence.item() * 100

            return predicted_class, confidence_percent


        def main():

            model, classes, img_size = load_model(CHECKPOINT_PATH)
            if model is None:
                return


            if not os.path.exists(IMG_FOLDER):
                print(f"Папка '{IMG_FOLDER}' не найдена")
                return


            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
            image_files = []

            for ext in image_extensions:
                image_files.extend(glob.glob(os.path.join(IMG_FOLDER, ext)))

            if not image_files:
                print(f"В папке '{IMG_FOLDER}' не найдено изображений")
                return

            print(f"Найдено {len(image_files)} изображений в папке '{IMG_FOLDER}':")
            print("-" * 50)


            results = []
            for image_path in sorted(image_files):
                filename = os.path.basename(image_path)
                predicted_class, confidence = predict_image(model, classes, img_size, image_path)

                if predicted_class is not None:
                    results.append(predicted_class)
                    print(f"📸 {filename}: '{predicted_class}' (уверенность: {confidence:.1f}%)")

            print("-" * 50)
            print(f"Всего обработано: {len(results)} изображений")


            print("\nРезультаты (предсказанные классы):")
            import requests
            from mistralai import Mistral
            itog_str = ""
            for result in results:
                if result == 'z':
                  result = '='
                if result == 'dec':
                  result = ''
                if result == 'sub':
                  result = '-'
                if result == 'add':
                  result = '+'
                itog_str += result
                print(result)
            print(itog_str)
            model = "mistral-large-latest"

            client = Mistral(api_key= "2QOIKSyg6R6ehnxUIhGr5NWOdeNlZ4GJ")
            chat_response = client.chat.complete( model= model,
                messages = [
                    {
                        "role": "user",
                        "content": "Ответь пожалуйста и затем убери форматирование  LATEX  НАПРИМЕР {frac} всё и напиши просто текстом обьяснения решения этого уравнения, в конце напиши ответ максимально просто" + itog_str,
                    },
                ]
            )
            print(chat_response.choices[0].message.content)
            bot.send_message(message.chat.id, chat_response.choices[0].message.content)

        if __name__ == "__main__":
            main()




@bot.message_handler(func=lambda message: True)
def all_messages(message):
    answerAI = chatAI(message.text)
    bot.reply_to(message, answerAI)

bot.infinity_polling()