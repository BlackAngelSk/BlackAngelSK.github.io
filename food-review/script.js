// Get the form and reviews container
const reviewForm = document.getElementById('reviewForm');
const reviewsContainer = document.getElementById('reviewsContainer');

// Function to get star display based on rating
function getStars(rating) {
    const n = Math.max(0, Math.min(5, parseInt(rating, 10) || 0));
    return '★'.repeat(n) + '☆'.repeat(5 - n);
}

// Function to get current date
function getCurrentDate() {
    const options = { year: 'numeric', month: 'short', day: 'numeric' };
    return new Date().toLocaleDateString('en-US', options);
}

// Only allow real http(s)/relative image URLs — blocks javascript: and data: URLs
function safeImageUrl(url) {
    const value = String(url || '').trim();
    if (!value) return '';
    try {
        const parsed = new URL(value, window.location.href);
        return (parsed.protocol === 'http:' || parsed.protocol === 'https:') ? parsed.href : '';
    } catch (e) {
        return '';
    }
}

// Build a text node-free element helper (never touches innerHTML with user data)
function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
}

// Function to create a review card
function createReviewCard(dishName, restaurant, rating, reviewText, reviewerName, imageUrl) {
    const reviewCard = document.createElement('div');
    reviewCard.className = 'review-card';

    const header = el('div', 'review-header');

    // Use default placeholder if no (valid) image is provided
    const safeUrl = safeImageUrl(imageUrl);
    if (safeUrl) {
        const img = document.createElement('img');
        img.src = safeUrl;
        img.alt = dishName;
        img.className = 'food-image';
        header.appendChild(img);
    } else {
        const placeholder = el('div', 'food-image placeholder-default');
        placeholder.appendChild(el('span', 'placeholder-text', '🍽️ ' + dishName));
        header.appendChild(placeholder);
    }

    const ratingDiv = el('div', 'rating');
    ratingDiv.appendChild(el('span', 'stars', getStars(rating)));
    ratingDiv.appendChild(el('span', 'rating-number', rating + '/5'));
    header.appendChild(ratingDiv);
    reviewCard.appendChild(header);

    const content = el('div', 'review-content');
    content.appendChild(el('h3', null, dishName));
    content.appendChild(el('p', 'restaurant', '🏪 Restaurant: ' + restaurant));
    content.appendChild(el('p', 'review-text', reviewText));

    const meta = el('div', 'review-meta');
    meta.appendChild(el('span', 'reviewer', 'Reviewed by: ' + reviewerName));
    meta.appendChild(el('span', 'date', getCurrentDate()));
    content.appendChild(meta);
    reviewCard.appendChild(content);

    return reviewCard;
}

// Handle form submission
reviewForm.addEventListener('submit', function(e) {
    e.preventDefault();

    // Get form values
    const dishName = document.getElementById('dishName').value;
    const restaurant = document.getElementById('restaurant').value;
    const rating = document.getElementById('rating').value;
    const reviewText = document.getElementById('reviewText').value;
    const reviewerName = document.getElementById('reviewerName').value;
    const imageUrl = document.getElementById('imageUrl').value;

    // Create and add the new review card
    const newReview = createReviewCard(dishName, restaurant, rating, reviewText, reviewerName, imageUrl);
    reviewsContainer.insertBefore(newReview, reviewsContainer.firstChild);

    // Reset the form
    reviewForm.reset();

    // Show success message
    alert('Review submitted successfully!');

    // Scroll to the reviews section
    document.getElementById('reviews').scrollIntoView({ behavior: 'smooth' });

    // Add animation to the new card
    newReview.style.animation = 'slideIn 0.5s ease-out';
});

// Add CSS animation
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
`;
document.head.appendChild(style);

// Smooth scrolling for navigation links
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function(e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({ behavior: 'smooth' });
        }
    });
});
