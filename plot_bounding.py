import cv2

def draw_bounding_box(image_path, coordinates, output_path):
    """
    Draw bounding boxes on the image and save the result.

    :param image_path: Path to the input image.
    :param coordinates: List of tuples containing the top-left and bottom-right
                        coordinates of the bounding boxes. E.g.,
                        [((x1, y1), (x2, y2)), ((x3, y3), (x4, y4))]
    :param output_path: Path to save the output image.
    """
    # Load the image
    image = cv2.imread(image_path)

    # Loop through all coordinates and draw the bounding boxes
    for (top_left, bottom_right) in coordinates:
        cv2.rectangle(image, top_left, bottom_right, (0, 0, 255), 2)  # Red color in BGR

    # Save the image with bounding boxes
    cv2.imwrite(output_path, image)

# Example usage
image_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/query.jpg"
output_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/query_box.jpg"
# Coordinates for the green square and yellow car
coordinates = [((50, 50), (150, 150)), ((200, 200), (300, 300))]  # Example coordinates

draw_bounding_box(image_path, coordinates, output_path)


 
