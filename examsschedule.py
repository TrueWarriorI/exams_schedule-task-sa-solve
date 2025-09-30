import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from copy import deepcopy
import random

class ExamTimetabling:
    def __init__(self, n_exams=15, n_students=50, n_rooms=4, n_timeslots=8):
        """
        Инициализация задачи расписания экзаменов
        
        Args:
            n_exams: количество экзаменов
            n_students: количество студентов
            n_rooms: количество аудиторий
            n_timeslots: количество временных слотов
        """
        self.n_exams = n_exams
        self.n_students = n_students
        self.n_rooms = n_rooms
        self.n_timeslots = n_timeslots
        
        # Генерация данных: какие студенты сдают какие экзамены
        self.student_exams = self._generate_student_exams()
        
        # Вместимость аудиторий
        self.room_capacity = np.random.randint(15, 35, size=n_rooms)
        
        # Начальное случайное расписание
        self.schedule = self._generate_initial_schedule()
        
        # История для визуализации
        self.history = {
            'energy': [],
            'temperature': [],
            'conflicts': [],
            'gaps': [],
            'iterations': []
        }
        
    def _generate_student_exams(self):
        """Генерирует матрицу: какие студенты сдают какие экзамены"""
        student_exams = np.zeros((self.n_students, self.n_exams), dtype=bool)
        
        # Каждый студент сдает от 3 до 6 экзаменов
        for student in range(self.n_students):
            n_exams_for_student = np.random.randint(3, 7)
            exams = np.random.choice(self.n_exams, n_exams_for_student, replace=False)
            student_exams[student, exams] = True
            
        return student_exams
    
    def _generate_initial_schedule(self):
        """Генерирует начальное случайное расписание"""
        schedule = []
        for exam in range(self.n_exams):
            timeslot = np.random.randint(0, self.n_timeslots)
            room = np.random.randint(0, self.n_rooms)
            schedule.append({'exam': exam, 'timeslot': timeslot, 'room': room})
        return schedule
    
    def calculate_energy(self, schedule):
        """
        Вычисляет энергию (стоимость) расписания
        Включает штрафы за:
        1. Конфликты (студент сдает 2 экзамена одновременно) - жесткое ограничение
        2. Окна у студентов - мягкое ограничение
        3. Перегрузку аудиторий - жесткое ограничение
        """
        energy = 0
        conflicts = 0
        gaps = 0
        
        # 1. Проверка конфликтов
        for student in range(self.n_students):
            student_schedule = {}
            for item in schedule:
                exam_id = item['exam']
                if self.student_exams[student, exam_id]:
                    timeslot = item['timeslot']
                    if timeslot in student_schedule:
                        conflicts += 1
                        energy += 1000  # Большой штраф за конфликт
                    student_schedule[timeslot] = exam_id
        
        # 2. Подсчет окон у студентов
        for student in range(self.n_students):
            timeslots = []
            for item in schedule:
                if self.student_exams[student, item['exam']]:
                    timeslots.append(item['timeslot'])
            
            if len(timeslots) > 1:
                timeslots.sort()
                # Окна = разница между первым и последним экзаменом минус количество экзаменов
                span = timeslots[-1] - timeslots[0] + 1
                actual_gaps = span - len(timeslots)
                gaps += actual_gaps
                energy += actual_gaps * 10  # Штраф за каждое окно
        
        # 3. Проверка перегрузки аудиторий
        for timeslot in range(self.n_timeslots):
            for room in range(self.n_rooms):
                # Подсчет студентов в данной аудитории в данное время
                students_count = 0
                for item in schedule:
                    if item['timeslot'] == timeslot and item['room'] == room:
                        exam_id = item['exam']
                        students_count += np.sum(self.student_exams[:, exam_id])
                
                if students_count > self.room_capacity[room]:
                    overflow = students_count - self.room_capacity[room]
                    energy += overflow * 500  # Большой штраф за переполнение
        
        return energy, conflicts, gaps
    
    def get_neighbor(self, schedule):
        """Генерирует соседнее решение"""
        new_schedule = deepcopy(schedule)
        
        # Выбираем случайную операцию
        operation = random.choice(['move', 'swap'])
        
        if operation == 'move':
            # Перемещаем случайный экзамен в другой слот/аудиторию
            exam_idx = random.randint(0, self.n_exams - 1)
            new_schedule[exam_idx]['timeslot'] = random.randint(0, self.n_timeslots - 1)
            new_schedule[exam_idx]['room'] = random.randint(0, self.n_rooms - 1)
        else:
            # Меняем два экзамена местами
            idx1, idx2 = random.sample(range(self.n_exams), 2)
            new_schedule[idx1]['timeslot'], new_schedule[idx2]['timeslot'] = \
                new_schedule[idx2]['timeslot'], new_schedule[idx1]['timeslot']
            new_schedule[idx1]['room'], new_schedule[idx2]['room'] = \
                new_schedule[idx2]['room'], new_schedule[idx1]['room']
        
        return new_schedule
    
    def simulated_annealing(self, initial_temp=1000, cooling_rate=0.995, 
                          min_temp=1, max_iterations=10000):
        """
        Метод имитации отжига
        
        Args:
            initial_temp: начальная температура
            cooling_rate: коэффициент охлаждения
            min_temp: минимальная температура
            max_iterations: максимальное количество итераций
        """
        current_schedule = deepcopy(self.schedule)
        current_energy, current_conflicts, current_gaps = self.calculate_energy(current_schedule)
        
        best_schedule = deepcopy(current_schedule)
        best_energy = current_energy
        
        temperature = initial_temp
        iteration = 0
        
        print(f"Начальная энергия: {current_energy:.2f}")
        print(f"Конфликты: {current_conflicts}, Окна: {current_gaps}\n")
        
        while temperature > min_temp and iteration < max_iterations:
            # Генерируем соседнее решение
            new_schedule = self.get_neighbor(current_schedule)
            new_energy, new_conflicts, new_gaps = self.calculate_energy(new_schedule)
            
            # Вычисляем разницу энергий
            delta_energy = new_energy - current_energy
            
            # Принимаем или отвергаем новое решение
            if delta_energy < 0 or random.random() < np.exp(-delta_energy / temperature):
                current_schedule = new_schedule
                current_energy = new_energy
                current_conflicts = new_conflicts
                current_gaps = new_gaps
                
                # Обновляем лучшее решение
                if current_energy < best_energy:
                    best_schedule = deepcopy(current_schedule)
                    best_energy = current_energy
            
            # Сохраняем историю каждые 50 итераций
            if iteration % 50 == 0:
                self.history['energy'].append(current_energy)
                self.history['temperature'].append(temperature)
                self.history['conflicts'].append(current_conflicts)
                self.history['gaps'].append(current_gaps)
                self.history['iterations'].append(iteration)
                
                if iteration % 500 == 0:
                    print(f"Итерация {iteration}: T={temperature:.2f}, "
                          f"E={current_energy:.2f}, Конфликты={current_conflicts}, "
                          f"Окна={current_gaps}")
            
            # Охлаждение
            temperature *= cooling_rate
            iteration += 1
        
        print(f"\n{'='*60}")
        print(f"Оптимизация завершена!")
        print(f"Лучшая энергия: {best_energy:.2f}")
        best_conflicts = self.calculate_energy(best_schedule)[1]
        best_gaps = self.calculate_energy(best_schedule)[2]
        print(f"Конфликты: {best_conflicts}, Окна: {best_gaps}")
        
        self.schedule = best_schedule
        return best_schedule, best_energy
    
    def visualize_results(self):
        """Визуализация результатов оптимизации"""
        fig = plt.figure(figsize=(16, 10))
        
        # 1. График изменения энергии
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(self.history['iterations'], self.history['energy'], 
                linewidth=2, color='#2E86AB')
        ax1.set_xlabel('Итерация', fontsize=11)
        ax1.set_ylabel('Энергия', fontsize=11)
        ax1.set_title('Изменение энергии системы', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # 2. График изменения температуры
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(self.history['iterations'], self.history['temperature'], 
                linewidth=2, color='#A23B72')
        ax2.set_xlabel('Итерация', fontsize=11)
        ax2.set_ylabel('Температура', fontsize=11)
        ax2.set_title('Охлаждение системы', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # 3. График конфликтов и окон
        ax3 = plt.subplot(2, 3, 3)
        ax3.plot(self.history['iterations'], self.history['conflicts'], 
                label='Конфликты', linewidth=2, color='#E63946')
        ax3.plot(self.history['iterations'], self.history['gaps'], 
                label='Окна', linewidth=2, color='#F77F00')
        ax3.set_xlabel('Итерация', fontsize=11)
        ax3.set_ylabel('Количество', fontsize=11)
        ax3.set_title('Конфликты и окна', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Визуализация финального расписания
        ax4 = plt.subplot(2, 3, (4, 6))
        
        # Создаем матрицу расписания
        schedule_matrix = np.full((self.n_timeslots, self.n_rooms), -1)
        for item in self.schedule:
            schedule_matrix[item['timeslot'], item['room']] = item['exam']
        
        # Создаем цветную карту
        cmap = plt.cm.get_cmap('tab20', self.n_exams)
        colors = np.zeros((self.n_timeslots, self.n_rooms, 4))
        
        for i in range(self.n_timeslots):
            for j in range(self.n_rooms):
                if schedule_matrix[i, j] >= 0:
                    colors[i, j] = cmap(schedule_matrix[i, j])
                else:
                    colors[i, j] = [0.95, 0.95, 0.95, 1]
        
        ax4.imshow(colors, aspect='auto')
        
        # Добавляем подписи
        for i in range(self.n_timeslots):
            for j in range(self.n_rooms):
                exam_id = schedule_matrix[i, j]
                if exam_id >= 0:
                    n_students = np.sum(self.student_exams[:, exam_id])
                    text = f"Ex{exam_id}\n({n_students}ст)"
                    ax4.text(j, i, text, ha='center', va='center', 
                            fontsize=9, fontweight='bold')
        
        ax4.set_xticks(range(self.n_rooms))
        ax4.set_xticklabels([f'Ауд.{i+1}\n({self.room_capacity[i]}мест)' 
                             for i in range(self.n_rooms)])
        ax4.set_yticks(range(self.n_timeslots))
        ax4.set_yticklabels([f'Слот {i+1}' for i in range(self.n_timeslots)])
        ax4.set_title('Оптимальное расписание экзаменов', 
                     fontsize=13, fontweight='bold', pad=15)
        
        # Добавляем сетку
        for i in range(self.n_timeslots + 1):
            ax4.axhline(i - 0.5, color='black', linewidth=1.5)
        for j in range(self.n_rooms + 1):
            ax4.axvline(j - 0.5, color='black', linewidth=1.5)
        
        plt.tight_layout()
        plt.savefig('exam_schedule_optimization.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def print_schedule_details(self):
        """Выводит детали расписания"""
        print(f"\n{'='*60}")
        print("ДЕТАЛИ ОПТИМАЛЬНОГО РАСПИСАНИЯ")
        print(f"{'='*60}\n")
        
        for timeslot in range(self.n_timeslots):
            print(f"ВРЕМЕННОЙ СЛОТ {timeslot + 1}:")
            for item in self.schedule:
                if item['timeslot'] == timeslot:
                    exam_id = item['exam']
                    room = item['room']
                    n_students = np.sum(self.student_exams[:, exam_id])
                    print(f"  Экзамен {exam_id:2d} | Аудитория {room+1} "
                          f"(вместимость: {self.room_capacity[room]}) | "
                          f"Студентов: {n_students}")
            print()


# Запуск оптимизации
if __name__ == "__main__":
    # Устанавливаем seed для воспроизводимости
    np.random.seed(42)
    random.seed(42)
    
    # Создаем задачу
    print("Создание задачи расписания экзаменов...")
    problem = ExamTimetabling(n_exams=15, n_students=50, n_rooms=4, n_timeslots=8)
    
    # Запускаем алгоритм отжига
    print("\nЗапуск алгоритма имитации отжига...\n")
    best_schedule, best_energy = problem.simulated_annealing(
        initial_temp=1000,
        cooling_rate=0.995,
        min_temp=1,
        max_iterations=10000
    )
    
    # Визуализируем результаты
    print("\nСоздание визуализации...")
    problem.visualize_results()
    
    # Выводим детали расписания
    problem.print_schedule_details()
