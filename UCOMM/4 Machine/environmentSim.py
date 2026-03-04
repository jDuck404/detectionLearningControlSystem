import numpy as np
import matplotlib.pyplot as plt
import csv as csv

def make_2d_gaussian(shape, mu_x, mu_y, sigma_x, sigma_y, amplitude=1.0, precision = 1):
    """
    Generates a 2D Gaussian array.

    Args:
        shape (tuple): The (height, width) of the output array.
        mu_x (float): The mean (center) along the x-axis.
        mu_y (float): The mean (center) along the y-axis.
        sigma_x (float): The standard deviation along the x-axis.
        sigma_y (float): The standard deviation along the y-axis.
        amplitude (float): The peak value of the Gaussian.

    Returns:
        numpy.ndarray: A 2D array representing the Gaussian distribution.
    """
    height, width = shape
    x = np.linspace(0, (precision*width) - 1, width)
    y = np.linspace(0, (precision*height) - 1, height)
    x, y = np.meshgrid(x, y)

    gaussian = amplitude * np.exp(-(((x - mu_x)**2 / (2 * sigma_x**2)) +
                                     ((y - mu_y)**2 / (2 * sigma_y**2))))
    return gaussian

# Example usage:
array_shape = (100, 100)  # Height and width of the Gaussian array
center_x = 50
center_y = 50
std_dev_x = 50
std_dev_y = 20
peak_amplitude = 1.0
precision = 0.1

gaussian_2d = make_2d_gaussian(array_shape, 60, 30, std_dev_x, std_dev_y, peak_amplitude)
gaussian_2d2 = make_2d_gaussian(array_shape, 25, 70,20,10,0.5)

merge_gauss = gaussian_2d + gaussian_2d2

def normalize_2d(matrix):
    norm = np.linalg.norm(matrix)
    matrix = matrix/norm  # normalized matrix
    return matrix

gaussian_2d_norm = normalize_2d(merge_gauss)
# Visualize the 2D Gaussian
plt.imshow(gaussian_2d_norm, cmap='viridis')
plt.colorbar(label='Intensity')
plt.title('2D Gaussian Distribution')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.show()

with open("new_file2.csv","w+", newline='') as my_csv:
    csvWriter = csv.writer(my_csv)
    csvWriter.writerows(gaussian_2d_norm)
my_csv.close()